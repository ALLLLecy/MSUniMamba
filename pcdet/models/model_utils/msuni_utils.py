import copy
from functools import partial
import math
import random
from typing import Optional, Union, List
 
from timm.models.layers import DropPath
import torch
import torch.nn as nn
from torch import Tensor
from pcdet.utils.spconv_utils import spconv, replace_feature
import torch.nn.functional as F
from mamba_ssm import Block as MambaBlock
import torch.utils.checkpoint as cp
import torch_scatter
from pcdet.models.backbones_3d.spconv_backbone import SparseBasicBlock
from pcdet.models.model_utils.dw_spconv import SparseDwConv


def _init_weights(
    module,
    n_layer,
    initializer_range=0.02,  # Now only used for embedding layer.
    rescale_prenorm_residual=True,
    n_residuals_per_layer=1,  # Change to 2 if we have MLP
):
    if isinstance(module, nn.Linear):
        if module.bias is not None:
            if not getattr(module.bias, "_no_reinit", False):
                nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, std=initializer_range)

    if rescale_prenorm_residual:
        # Reinitialize selected weights subject to the OpenAI GPT-2 Paper Scheme:
        #   > A modified initialization which accounts for the accumulation on the residual path with model depth. Scale
        #   > the weights of residual layers at initialization by a factor of 1/√N where N is the # of residual layers.
        #   >   -- GPT-2 :: https://openai.com/blog/better-language-models/
        #
        # Reference (Megatron-LM): https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/model/gpt_model.py
        for name, p in module.named_parameters():
            if name in ["out_proj.weight", "fc2.weight"]:
                # Special Scaled Initialization --> There are 2 Layer Norms per Transformer Block
                # Following Pytorch init, except scale by 1/sqrt(2 * n_layer)
                # We need to reinit p since this code could be called multiple times
                # Having just p *= scale would repeatedly scale it down
                nn.init.kaiming_uniform_(p, a=math.sqrt(5))
                with torch.no_grad():
                    p /= math.sqrt(n_residuals_per_layer * n_layer)


class PositionEmbeddingLearned(nn.Module):
    """
    Absolute pos embedding, learned.
    """

    def __init__(self, input_channel, num_lvls=3, with_scale=False, with_fourier=False, num_pos_feats=288):
        super().__init__()
        self.with_fourier = with_fourier
        input_channel = input_channel * 2 if self.with_fourier else input_channel
        self.embedding_head = nn.Sequential(
            nn.Linear(input_channel, num_pos_feats),
            nn.LayerNorm(num_pos_feats),
            nn.ReLU(inplace=True),
            nn.Linear(num_pos_feats, num_pos_feats),
        )
        self.num_lvls = num_lvls
        self.with_scale = with_scale

        if with_scale:
            self.scale = nn.Embedding(num_lvls, num_pos_feats)
            nn.init.trunc_normal_(self.scale.weight, std=0.02)

        self.init_weights()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm1d, nn.SyncBatchNorm, nn.LayerNorm)):
                nn.init.constant_(m.weight, 1)
                if hasattr(m, 'bias') and m.bias is not None:
                    nn.init.constant_(m.bias, 0)

        last_layer = self.embedding_head[-1]
        if isinstance(last_layer, nn.Linear):
            nn.init.zeros_(last_layer.weight)
            if last_layer.bias is not None:
                nn.init.zeros_(last_layer.bias)

    def get_pos_embed(self, spatial_shape, coors, embed_layer, normalize_pos=True):
        '''
        Args:
        coors_in_win: shape=[N, 3], order: z, y, x
        '''
        # [N,]
        window_shape = spatial_shape[::-1]  # spatial_shape:   win_z, win_y, win_x ---> win_x, win_y, win_z

        embed_layer = embed_layer
        if len(window_shape) == 2:
            ndim = 2
            win_x, win_y = window_shape
            win_z = 0
        elif window_shape[-1] == 1:
            ndim = 2
            win_x, win_y = window_shape[:2]
            win_z = 0
        else:
            win_x, win_y, win_z = window_shape
            ndim = 3

        z, y, x = coors[:, 0].float() - win_z / 2, coors[:, 1].float() - win_y / 2, coors[:, 2].float() - win_x / 2

        if normalize_pos:
            x = x / win_x * 2 * 3.1415  # [-pi, pi]
            y = y / win_y * 2 * 3.1415  # [-pi, pi]
            z = z / win_z * 2 * 3.1415  # [-pi, pi]

        if self.with_fourier:
            x = torch.stack([torch.sin(x), torch.cos(x)], dim=-1)
            y = torch.stack([torch.sin(y), torch.cos(y)], dim=-1)
            z = torch.stack([torch.sin(z), torch.cos(z)], dim=-1)
            location = torch.cat([x, y, z], dim=-1) # [N, 6]
        else:
            location = torch.stack((x, y, z), dim=-1)
        pos_embed = embed_layer(location)

        return pos_embed

    def forward(self, xs):
        assert len(xs) == self.num_lvls, f"Expected {self.num_lvls} input tensors, got {len(xs)}"

        out = []
        for i, x in enumerate(xs):
            coords = x.indices[:, 1:]  # [N, 3] or [N, 2]
            sparse_shape = x.spatial_shape  # [D, H, W] or
            pos_embed = self.get_pos_embed(sparse_shape, coords, self.embedding_head)
            if self.with_scale:
                scale_embed = self.scale.weight[i].view(1, -1)
                pos_embed = pos_embed + scale_embed

            x = replace_feature(x, x.features + pos_embed)
            out.append(x)
        return out


class ConditionPositionEmbedding(nn.Module):
    """
    Conditional pos embedding.
    """

    def __init__(self, input_channel, num_lvls=3, kernel_size=3, with_scale=False, indice_key=None):
        super().__init__()
        self.num_lvls = num_lvls
        self.with_scale = with_scale

        self.cpe = nn.ModuleList()
        for i in range(num_lvls):
            self.cpe.append(
                SparseDwConv(
                    3,
                    input_channel,
                    kernel_size=kernel_size,
                    padding=kernel_size // 2, 
                    bias=True,
                    indice_key=f"{indice_key}_cpe_lvl{i}"
                )
            )
        
        if with_scale:
            self.scale = nn.Embedding(num_lvls, input_channel)
            nn.init.zeros_(self.scale.weight)

        self.init_weights()

    def init_weights(self):
        for _, m in self.named_modules():
            if isinstance(m, (spconv.SubMConv2d, spconv.SubMConv3d, SparseDwConv)):
                nn.init.kaiming_normal_(m.weight)
                if hasattr(m, 'bias') and m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm1d, nn.SyncBatchNorm)):
                nn.init.constant_(m.weight, 1)
                if hasattr(m, 'bias') and m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, xs):
        """
        Args:
            xs: List[spconv.SparseConvTensor]
        Returns:
            out: List[spconv.SparseConvTensor] (Features added with positional info)
        """
        assert len(xs) == self.num_lvls, f"Expected {self.num_lvls} inputs, got {len(xs)}"

        out = []
        for i, x in enumerate(xs):
            pos_embed = self.cpe[i](x).features
            
            if self.with_scale:
                scale_embed = self.scale.weight[i].view(1, -1)
                pos_embed = pos_embed + scale_embed
            
            x = replace_feature(x, x.features + pos_embed)
            out.append(x)
            
        return out



class DWSparseMultiKernelBlock(spconv.SparseModule):
    def __init__(self, planes, kernel_size=[[3,3,3], [3,3,3], [3,3,3]], dilation=[[1,1,1], [1,1,1], [1,1,1]], stride=1, indice_key=None):
        super().__init__()
        assert len(kernel_size) == len(dilation) == 3, "Currently only support 3 different kernel sizes."
        norm_fn = partial(nn.BatchNorm1d, eps=1e-3, momentum=0.01)
        self.group_dim = planes // 4

        def make_branch(dim, k_size, d_size, suffix, use_act=True):
            if isinstance(k_size, (list, tuple)):
                padding = [(k - 1) * d // 2 for k, d in zip(k_size, d_size)]
            else:
                padding = (k_size - 1) * d_size // 2
            layers = [
                SparseDwConv(
                    3,
                    dim, kernel_size=k_size, stride=stride, 
                    dilation=d_size, padding=padding,
                    indice_key=f"{indice_key}_{suffix}"
                ),
                norm_fn(dim)
            ]
            if use_act:
                layers.append(nn.GELU())
            return spconv.SparseSequential(*layers)
        
        self.prewise = spconv.SparseSequential(
            spconv.SubMConv3d(
                planes, planes, kernel_size=1, stride=1, padding=0, bias=False,
                indice_key=f"{indice_key}_pw"
            ),
            norm_fn(planes),
            nn.GELU()
        )
        self.convwise_s = make_branch(self.group_dim, kernel_size[0], dilation[0], "s")
        self.convwise_m = make_branch(self.group_dim, kernel_size[1], dilation[1], "m")
        self.convwise_l = make_branch(self.group_dim, kernel_size[2], dilation[2], "l")
        self.pointwise = spconv.SparseSequential(
            spconv.SubMConv3d(
                planes, planes, kernel_size=1, stride=1, padding=0, bias=False,
                indice_key=f"{indice_key}_pw"
            ),
            norm_fn(planes)
        )
        self.act = nn.GELU()

        self.init_weights()

    def forward(self, x):
        identity = x

        x = self.prewise(x)
        x_s = replace_feature(x, x.features[:, :self.group_dim])
        x_m = replace_feature(x, x.features[:, self.group_dim:2*self.group_dim])
        x_l = replace_feature(x, x.features[:, 2*self.group_dim:3*self.group_dim])
        
        x_s = self.convwise_s(x_s).features
        x_m = self.convwise_m(x_m).features
        x_l = self.convwise_l(x_l).features
        x_i = x.features[:, 3*self.group_dim:]

        x2 = replace_feature(x, torch.cat([x_s, x_m, x_l, x_i], 1))
        x2 = self.pointwise(x2)

        x = replace_feature(x, self.act(identity.features + x2.features))
    
        return x
    
    def init_weights(self):
        for _, m in self.named_modules():
            if isinstance(m, (spconv.SubMConv2d, spconv.SubMConv3d, SparseDwConv)):
                nn.init.kaiming_normal_(m.weight)
                if hasattr(m, 'bias') and m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm1d, nn.SyncBatchNorm)):
                nn.init.constant_(m.weight, 1)
                if hasattr(m, 'bias') and m.bias is not None:
                    nn.init.constant_(m.bias, 0)


class SparseMultiKernelBlock(spconv.SparseModule):
    def __init__(self, planes, kernel_size=[[3,3,3], [3,3,3], [3,3,3]], dilation=[[1,1,1], [1,1,1], [1,1,1]], stride=1, indice_key=None):
        super().__init__()
        assert len(kernel_size) == len(dilation) == 3, "Currently only support 3 different kernel sizes."
        norm_fn = partial(nn.BatchNorm1d, eps=1e-3, momentum=0.01)
        self.group_dim = planes // 4

        def make_branch(dim, k_size, d_size, suffix, use_act=True):
            if isinstance(k_size, (list, tuple)):
                padding = [(k - 1) * d // 2 for k, d in zip(k_size, d_size)]
            else:
                padding = (k_size - 1) * d_size // 2
            layers = [
                spconv.SubMConv3d(
                    dim, dim, kernel_size=k_size, stride=stride, 
                    dilation=d_size, padding=padding, bias=False,
                    indice_key=f"{indice_key}_{suffix}"
                ),
                norm_fn(dim)
            ]
            if use_act:
                layers.append(nn.GELU())
            return spconv.SparseSequential(*layers)

        self.convwise_s = make_branch(self.group_dim, kernel_size[0], dilation[0], "s")
        self.convwise_m = make_branch(self.group_dim, kernel_size[1], dilation[1], "m")
        self.convwise_l = make_branch(self.group_dim, kernel_size[2], dilation[2], "l")
        self.pointwise = make_branch(planes, 1, 1, "pw", use_act=False)
        self.act = nn.GELU()

        self.init_weights()

    def forward(self, x):
        x_s = replace_feature(x, x.features[:, :self.group_dim])
        x_m = replace_feature(x, x.features[:, self.group_dim:2*self.group_dim])
        x_l = replace_feature(x, x.features[:, 2*self.group_dim:3*self.group_dim])
        
        x_s = self.convwise_s(x_s).features
        x_m = self.convwise_m(x_m).features
        x_l = self.convwise_l(x_l).features
        x_i = x.features[:, 3*self.group_dim:]

        x2 = replace_feature(x, torch.cat([x_s, x_m, x_l, x_i], 1))
        x2 = self.pointwise(x2)

        x = replace_feature(x, self.act(x.features + x2.features))
    
        return x
    
    def init_weights(self):
        for _, m in self.named_modules():
            if isinstance(m, (spconv.SubMConv2d, spconv.SubMConv3d)):
                nn.init.kaiming_normal_(m.weight)
                if hasattr(m, 'bias') and m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm1d, nn.SyncBatchNorm)):
                nn.init.constant_(m.weight, 1)
                if hasattr(m, 'bias') and m.bias is not None:
                    nn.init.constant_(m.bias, 0)


class DownSampling(nn.Module):
    def __init__(self, dim, down_scale=[2, 2, 2]):
        super().__init__()
        self.dim = dim
        self.norm_fn = nn.LayerNorm(dim)
        self.down_scale = down_scale

    
    def forward(self, x):
        down_scale = self.down_scale
        coords = x.indices.clone()
        coords[:, 3:4] = coords[:, 3:4] // down_scale[0]
        coords[:, 2:3] = coords[:, 2:3] // down_scale[1]
        coords[:, 1:2] = coords[:, 1:2] // down_scale[2]

        scale_xyz = (x.spatial_shape[0] // down_scale[2]) * (x.spatial_shape[1] // down_scale[1]) * (
                x.spatial_shape[2] // down_scale[0])
        scale_yz = (x.spatial_shape[0] // down_scale[2]) * (x.spatial_shape[1] // down_scale[1])
        scale_z = (x.spatial_shape[0] // down_scale[2])

        merge_coords = coords[:, 0].int() * scale_xyz + coords[:, 3] * scale_yz + coords[:, 2] * scale_z + coords[:, 1]

        new_sparse_shape = [math.ceil(x.spatial_shape[i] / down_scale[2 - i]) for i in range(3)]
        unq_coords, unq_inv = torch.unique(merge_coords, return_inverse=True, return_counts=False, dim=0)

        x_merge = torch_scatter.scatter_add(x.features, unq_inv, dim=0)
        x_merge = self.norm_fn(x_merge)

        unq_coords = unq_coords.int()
        voxel_coords = torch.stack((unq_coords // scale_xyz,
                                    (unq_coords % scale_xyz) // scale_yz,
                                    (unq_coords % scale_yz) // scale_z,
                                    unq_coords % scale_z), dim=1)
        voxel_coords = voxel_coords[:, [0, 3, 2, 1]]

        x_merge = spconv.SparseConvTensor(
            features=x_merge,
            indices=voxel_coords.int(),
            spatial_shape=new_sparse_shape,
            batch_size=x.batch_size
        )

        return x_merge, unq_inv


class SparseRefineBlock(spconv.SparseModule):
    def __init__(self, planes, decoder_type='Conv', indice_key=None):
        super().__init__()
        self.decoder_type = decoder_type
        norm_fn = partial(nn.BatchNorm1d, eps=1e-3, momentum=0.01)
        
        if decoder_type == 'Conv':
            self.reduce = spconv.SparseSequential(
                spconv.SubMConv3d(planes * 2, planes, kernel_size=1, bias=False, indice_key=f"{indice_key}_reduce"),
                norm_fn(planes),
                nn.GELU()
            )
        
        elif decoder_type == 'Sum':
            self.reduce = nn.Identity() 
            
        elif decoder_type == 'WSum':
            self.reduce = nn.Identity()
            self.fusion_weight = nn.Parameter(torch.ones(2, dtype=torch.float32))
            self.epsilon = 1e-4

        else:
            raise ValueError(f"Unknown decoder_type: {decoder_type}")

        self.refine = spconv.SparseSequential(
            spconv.SubMConv3d(planes, planes, kernel_size=3, padding=1, bias=False, indice_key=f"{indice_key}_refine"),
            norm_fn(planes),
        )
        self.act = nn.GELU()

    def forward(self, x):
        # x.features.shape = [N, 2 * planes]
        if self.decoder_type == 'Conv':
            x = self.reduce(x)
        
        elif self.decoder_type == 'Sum':
            input_dim = x.features.shape[1]
            half_dim = input_dim // 2
            
            feat_up = x.features[:, :half_dim]
            feat_skip = x.features[:, half_dim:]
            
            x = x.replace_feature(feat_up + feat_skip)
            
        elif self.decoder_type == 'WSum':
            input_dim = x.features.shape[1]
            half_dim = input_dim // 2
            
            feat_up = x.features[:, :half_dim]
            feat_skip = x.features[:, half_dim:]
            w = F.softplus(self.fusion_weight)

            weight_sum = w.sum() + self.epsilon
            w_norm = w / weight_sum
            
            weighted_feat = feat_up * w_norm[0] + feat_skip * w_norm[1]
            x = x.replace_feature(weighted_feat)

        identity = x
        x = self.refine(x)
        x = replace_feature(x, self.act(identity.features + x.features))
        
        return x
    

class UpSampling(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x, up_x, unq_inv):
        n, c = x.features.shape

        x_copy = torch.gather(x.features, 0, unq_inv.unsqueeze(1).repeat(1, c))
        up_x = up_x.replace_feature(torch.cat([up_x.features, x_copy], dim=1))

        return up_x

class MSB(nn.Module):
    def __init__(
            self,
            input_channel,
            num_lvls=3,
            operator=None,
            layer_idx=0,
            with_cp=True
    ):
        super().__init__()

        self.input_channel = input_channel
        self.layer_idx = layer_idx
        self.num_lvls = num_lvls

        self.alternating = getattr(operator, "ALTERNATING", False)

        operator_cfg = {}
        operator_cfg["d_model"] = input_channel
        operator_cfg["d_state"] = operator.D_STATE
        operator_cfg["d_conv"] = operator.D_CONV
        operator_cfg["expand"] = operator.EXPAND
        operator_cfg["drop_path"] = operator.DROP_PATH
        operator_cfg["with_cp"] = operator.CHECKPOINT and with_cp

        self.with_sep = operator.WITH_SEP
        self.sep_num = operator.SEP_NUM
        self.num_block = operator.BLOCK_NUM

        block_list = []
        for i in range(self.num_block):
            operator_cfg["layer_id"] = i + layer_idx
            block_list.append(MambaBlock(**operator_cfg))

        self.blocks = nn.ModuleList(block_list)

        # --- 配置 Tokens ---
        if self.num_lvls > 1 and self.with_sep:
            # Token shape: [Num_Blocks, Num_Intervals, Sep_Len, Dim]
            self.tokens = nn.Parameter(torch.randn(self.num_block), self.num_lvls - 1, self.sep_num, input_channel)
            nn.init.trunc_normal_(self.tokens, std=0.02)
        else:
            self.register_parameter("tokens", None)

    def forward(self, xs, manager=None):
        """
        Args:
            xs: List[spconv.SparseConvTensor]
            manager: SerializationManager
        """
        assert manager is not None, "MSB requires SerializationManager"
        
        bs = xs[0].batch_size
        num_lvls = len(xs)
        input_dim = xs[0].features.shape[1]
        dtype = xs[0].features.dtype
        device = xs[0].features.device
        
        # 1. 获取坐标 (所有层)
        coords_list = [x.indices for x in xs]
        
        # --- A. 计算标准索引 (Normal Mapping) ---
        # 无论是否开启交替模式，偶数层(0, 2...)总是需要标准顺序
        indices_dict_normal = manager(coords_list, bs)

        # --- B. 计算转置索引 (Transposed Mapping) ---
        # 仅当开启 alternating_order 时才计算，节省开销
        indices_dict_trans = None
        if self.alternating:
            coords_list_trans = []
            for coords in coords_list:
                coords_t = coords.clone()
                # 交换最后两列: 对于 spconv (b, z, y, x) 或 (b, y, x)，交换 x 和 y
                coords_t[:, -1], coords_t[:, -2] = coords[:, -2], coords[:, -1]
                coords_list_trans.append(coords_t)
            
            indices_dict_trans = manager(coords_list_trans, bs)

        # 2. 逐个 Block 处理
        for block_idx, block in enumerate(self.blocks):
            
            # --- C. 选择当前 Block 使用的索引映射 ---
            if self.alternating and (block_idx % 2 != 0):
                # 奇数层且开启了交替模式 -> 使用转置索引
                curr_indices_dict = indices_dict_trans
            else:
                # 偶数层 或 未开启模式 -> 使用标准索引
                curr_indices_dict = indices_dict_normal
            
            gather_inds_map = curr_indices_dict['inds_curt_to_next']
            scatter_inds_map = curr_indices_dict['inds_next_to_curt']

            # 输出 Buffer (用于 scatter 回去)
            output_buffer = [torch.zeros_like(x.features) for x in xs]

            for b in range(bs):
                # --- D. 统计、提取与准备 ---
                raw_b_feats = []
                b_counts = []
                b_masks = []
                
                for lvl in range(num_lvls):
                    mask = coords_list[lvl][:, 0] == b
                    feats = xs[lvl].features[mask]
                    count = feats.shape[0]
                    b_counts.append(count)
                    b_masks.append(mask)
                    if count > 0:
                        raw_b_feats.append(feats)

                total_feat_len = sum(b_counts)
                if total_feat_len == 0:
                    continue

                # --- E. 准备 Canvas ---
                use_tokens = self.with_sep and self.tokens is not None and num_lvls > 1
                num_gaps = (num_lvls - 1) if use_tokens else 0
                total_seq_len = total_feat_len + num_gaps * self.sep_num
                
                seq_canvas = torch.zeros((1, total_seq_len, input_dim), dtype=dtype, device=device)

                # --- F. Gather (关键点：这里使用了动态选择的 gather_inds_map) ---
                raw_cat_feats = torch.cat(raw_b_feats, dim=0)
                sorted_feats = raw_cat_feats[gather_inds_map[b]] 

                # --- G. Inject to Canvas ---
                if not use_tokens:
                    seq_canvas[0] = sorted_feats
                    feat_mask = None
                else:
                    feat_mask = torch.zeros(total_seq_len, dtype=torch.bool)
                    ptr = 0
                    for lvl, count in enumerate(b_counts):
                        if count > 0:
                            feat_mask[ptr : ptr + count] = True
                            ptr += count
                        if lvl < num_lvls - 1:
                            ptr += self.sep_num
                    
                    feat_mask = feat_mask.to(device)
                    seq_canvas[0, feat_mask] = sorted_feats

                    # Inject Tokens
                    tokens_list = [self.tokens[block_idx][lvl] for lvl in range(num_gaps)]
                    tokens_flat = torch.cat(tokens_list, dim=0)
                    seq_canvas[0, ~feat_mask] = tokens_flat

                # --- H. Mamba Forward ---
                seq_out = block(seq_canvas)

                # --- I. Extract ---
                if not use_tokens:
                    clean_feats = seq_out.squeeze(0)
                else:
                    clean_feats = seq_out[0][feat_mask]

                # --- J. Scatter (关键点：使用动态选择的 scatter_inds_map) ---
                restored_feats = clean_feats[scatter_inds_map[b]]
                
                cur_restore_ptr = 0
                for lvl in range(num_lvls):
                    count = b_counts[lvl]
                    if count > 0:
                        output_buffer[lvl][b_masks[lvl]] = restored_feats[cur_restore_ptr : cur_restore_ptr + count]
                        cur_restore_ptr += count

            # 更新 Feature
            for lvl in range(num_lvls):
                xs[lvl] = xs[lvl].replace_feature(output_buffer[lvl])

        return xs
    
class MSUniLayer(nn.Module):
    def __init__(self, input_channel, num_levels, num_blocks, 
                 encoder_type, decoder_type, mixer,
                 encoder_kernel=[[3,3,3], [3,3,3], [3,3,3]], encoder_dilation=[[1,1,1], [3,3,3], [5,5,5]],
                 operator_cfg=None, n_layer=0, with_cp=True):
        super().__init__()
        self.n_layer = n_layer
        self.encoder = nn.ModuleList()
        self.downsampling = nn.ModuleList()
        for idx in range(num_levels):
            if idx > 0:
                self.downsampling.append(DownSampling(input_channel))
            else:
                self.downsampling.append(nn.Identity())

            blocks = []
            for block in range(num_blocks):
                blocks.append(
                    self.build_encoder_block(
                        planes=input_channel, encoder_type=encoder_type, indice_key=f"{n_layer}_enc{idx}_block{block}", 
                        kernel_size=encoder_kernel, dilation=encoder_dilation
                    )
                )
            self.encoder.append(spconv.SparseSequential(*blocks))
        
        self.decoder = nn.ModuleList()
        self.upsampling = nn.ModuleList()
        for idx in range(num_levels - 1):
            self.upsampling.append(UpSampling(input_channel))
            self.decoder.append(SparseRefineBlock(planes=input_channel, decoder_type=decoder_type, indice_key=f"{n_layer}_dec{idx}"))

        self.mixer = None
        if mixer:
            self.mixer = MSB(input_channel=input_channel, num_lvls=num_levels, operator=operator_cfg, layer_idx=n_layer, with_cp=with_cp)
            self.pos_embed = ConditionPositionEmbedding(input_channel=input_channel, num_lvls=num_levels, with_scale=True, indice_key=f"{n_layer}_pos")
            self.mixer.apply(partial(_init_weights, n_layer=operator_cfg.BLOCK_NUM, n_residuals_per_layer=1))


    def show_features_map(self, sparse_tensor, title="Feature Map", save_dir="./features", index=0):
        """
        将 3D SparseConvTensor 转为 2D 特征图并可视化。
        
        Args:
            sparse_tensor: spconv.SparseConvTensor 对象
                        或包含 .features (N, C) 和 .indices (N, 4) 的对象
            spatial_shape_2d: (H, W) 目标 2D 特征图的尺寸
            title: 图像标题
        """
        import matplotlib.pyplot as plt
        import os
        import numpy as np
        # 1. 获取数据
        # 注意：spconv 的 indices 通常是 [batch_idx, z, y, x] 或 [batch_idx, x, y, z]
        # 这里假设标准顺序 [batch_idx, z, y, x]
        indices = sparse_tensor.indices  # shape: [N, 4]
        features = sparse_tensor.features # shape: [N, C]
        
        H, W = sparse_tensor.spatial_shape[1:]
        
        # 2. 压缩通道 & 压缩 Z 轴逻辑
        # 参考您的公式：feature_map = torch.abs(feature_map).sum(1)
        # 这一步计算每个非空 voxel 的激活强度
        voxel_intensity = torch.abs(features).sum(dim=1) # shape: [N]
        
        # 3. 提取 2D 坐标 (y, x)
        # indices[:, 0] 是 batch_idx
        # indices[:, 1] 是 z
        # indices[:, 2] 是 y
        # indices[:, 3] 是 x
        ys = indices[:, 2].long()
        xs = indices[:, 3].long()
        
        # 4. 创建 2D 画布并累加特征
        # 这一步代替了 view(N, C*D, H, W) 和 sum 操作，直接在 2D 平面上累加
        bev_map = torch.zeros((H, W), device=features.device)
        
        # 使用 index_put_ 进行累加 (accumulate=True)
        # 如果多个 voxel 投影到同一个 (y, x)，它们的值会自动相加 -> 等同于 sum(dim=D)
        bev_map.index_put_((ys, xs), voxel_intensity, accumulate=True)
        
        # 可选：归一化
        bev_map = bev_map / features.shape[1]
        
        # 5. 可视化
        plt.figure(figsize=(8, 6))
        plt.imshow(bev_map.cpu().numpy(), cmap='jet', origin='lower') # origin='lower' 对应常规坐标系
        plt.title(f"{title}_{index}")
        plt.colorbar(label='Activation Intensity')
        plt.axis('off') # 隐藏坐标轴
        
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, f"heatmap_{index}.png")
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved heatmap: {save_path}")


    def build_encoder_block(self, encoder_type, planes, indice_key, kernel_size, dilation):
        if encoder_type == "MKSB":
            return SparseMultiKernelBlock(planes=planes, indice_key=indice_key, kernel_size=kernel_size, dilation=dilation)
        elif encoder_type == "SBB":
            norm_fn = partial(nn.BatchNorm1d, eps=1e-3, momentum=0.01)
            return SparseBasicBlock(inplanes=planes, planes=planes, norm_fn=norm_fn, indice_key=indice_key)
        elif encoder_type == "DWMKSB":
            return DWSparseMultiKernelBlock(planes=planes, indice_key=indice_key, kernel_size=kernel_size, dilation=dilation)
        else:
            raise ValueError(f"Unknown DECODER_TYPE: {encoder_type}")

    def forward(self, x, manager=None):
        features = []
        index = []

        for idx, enc in enumerate(self.encoder):
            if idx > 0:
                x, unq_inv = self.downsampling[idx](x)
                index.append(unq_inv)

            x = enc(x)
            features.append(x)

        for idx, feats in enumerate(features):
            self.show_features_map(feats,  save_dir=f"./features/local/{self.n_layer}", index=idx)

        if self.mixer is not None:
            globals = list(features)
            globals = self.pos_embed(globals)
            for idx, feats in enumerate(globals):
                self.show_features_map(feats,  save_dir=f"./features/cpe/{self.n_layer}", index=idx)

            globals = self.mixer(globals, manager=manager)

            for idx, feats in enumerate(globals):
                self.show_features_map(feats,  save_dir=f"./features/global/{self.n_layer}", index=idx)

            new_features = []
            for i, (f_l, f_g) in enumerate(zip(features, globals)):
                f_new = f_l.replace_feature(f_l.features + f_g.features)
                new_features.append(f_new)
            
            features = new_features
            x = features[-1]
            for idx, feats in enumerate(features):
                self.show_features_map(feats, save_dir=f"./features/fusion/{self.n_layer}", index=idx)

        for idx, (dec, up, up_x, unq_inv) in enumerate(zip(self.decoder, self.upsampling, features[:-1][::-1], index[::-1])):
            x = up(x, up_x, unq_inv)
            self.show_features_map(x, save_dir=f"./features/up/{self.n_layer}", index=len(self.decoder) - idx - 1)
            x = dec(x)
            self.show_features_map(x, save_dir=f"./features/deconv/{self.n_layer}", index=len(self.decoder) - idx - 1)
        return x


class MSUniBlock(spconv.SparseModule):
    def __init__(self, 
                input_channels, 
                num_layers=2, num_lvls=3, num_blocks=2,
                encoder_type="SBB", decoder_type="Sum", mixer=False,
                encoder_kernel=[[3,3,3], [3,3,3], [3,3,3]], encoder_dilation=[[1,1,1], [3,3,3], [5,5,5]],
                operator_cfg=None, n_layer=0, 
                with_cp=True):
        super().__init__()
        self.dim = input_channels
        self.num_layers = num_layers
        self.num_lvls = num_lvls
        self.num_blocks = num_blocks

        self.layers = []
        for idx in range(num_layers):
            self.layers.append(MSUniLayer(
                input_channels, 
                num_lvls, num_blocks, 
                encoder_type=encoder_type,
                decoder_type=decoder_type,
                mixer=mixer,
                encoder_kernel=encoder_kernel, encoder_dilation=encoder_dilation,
                operator_cfg=operator_cfg, 
                n_layer=n_layer + (idx * 2), 
                with_cp=with_cp)
            )
        
        self.layers = nn.ModuleList(self.layers)



    def forward(self, x, manager=None):
        for idx, layer in enumerate(self.layers):
            x = layer(x, manager=manager)

        return x