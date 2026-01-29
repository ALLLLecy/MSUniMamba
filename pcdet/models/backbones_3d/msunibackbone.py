import torch
import torch.nn as nn
from functools import partial
from ...utils.spconv_utils import replace_feature, spconv
from .spconv_backbone import post_act_block, SparseBasicBlock
from ...utils.spconv_utils import replace_feature
from ..model_utils.msuni_utils import MSUniBlock

import torch.nn.functional as F


def scatter_nd(indices: torch.Tensor, updates: torch.Tensor,
               shape: torch.Tensor) -> torch.Tensor:
    """pytorch edition of tensorflow scatter_nd.

    this function don't contain except handle code. so use this carefully when
    indice repeats, don't support repeat add which is supported in tensorflow.
    """
    ret = torch.zeros(*shape, dtype=updates.dtype, device=updates.device)
    ndim = indices.shape[-1]
    output_shape = list(indices.shape[:-1]) + shape[indices.shape[-1]:]
    flatted_indices = indices.view(-1, ndim)
    slices = [flatted_indices[:, i] for i in range(ndim)]
    slices += [Ellipsis]
    ret[slices] = updates.view(*output_shape)
    return ret

class MySparseSequential(spconv.SparseSequential):
    """
    继承自 spconv.SparseSequential，增加了对 MSUniBlock 的特殊处理 (传递 manager)，
    同时保留了原生类处理普通层 (BN, ReLU) 的能力。
    """
    def forward(self, input, manager=None):
        for module in self:
            # --- 1. 特殊情况: MSUniBlock (需要传入 manager) ---
            if isinstance(module, MSUniBlock):
                input = module(input, manager=manager)
            
            # --- 2. 原生逻辑: Spconv 模块 (直接处理 SparseConvTensor) ---
            # 这里我们假设 spconv 模块是 SparseModule 或 SparseSequential
            elif isinstance(module, (spconv.SparseModule, spconv.SparseSequential)):
                input = module(input)
            
            # --- 3. 原生逻辑: 普通 PyTorch 模块 (BN, ReLU, Dropout 等) ---
            else:
                if isinstance(input, spconv.SparseConvTensor):
                    # 关键修复：如果输入是 SparseConvTensor，只对 features 进行操作
                    if input.indices.shape[0] != 0:
                        # 取出特征 -> 过层 -> 替换特征
                        input = input.replace_feature(module(input.features))
                    # 如果 indices 为空 (点云被稀疏化没了)，通常不做任何操作，直接透传
                else:
                    # 如果输入已经是普通 Tensor，直接过层
                    input = module(input)
                    
        return input

class AttnPillarPool(nn.Module):
    def __init__(self, dim, pillar_size=6):
        super().__init__()
        self.dim = dim
        self.pillar_size = pillar_size
        self.query_func = spconv.SparseMaxPool3d(
            (pillar_size, 1, 1), stride=(pillar_size, 1, 1), padding=0)
        self.norm = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, 8, batch_first=True)
        self.pos_embedding = nn.Embedding(pillar_size, dim)
        nn.init.normal_(self.pos_embedding.weight, std=.01)

    def forward(self, x):
       
        src = self.query_func(x)
        _, batch_win_inds = torch.unique(x.indices[:, [0, 2, 3]], return_inverse=True, dim=0)
     
        scatter_indices = torch.stack([batch_win_inds, x.indices[:, 1]], -1)
        num_pillars = int(batch_win_inds.max() + 1)
        key = value = scatter_nd(
            scatter_indices,  x.features, 
            [num_pillars, self.pillar_size, self.dim]
        )
        key_padding_mask = ~scatter_nd(
            scatter_indices, 
            torch.ones_like(x.features[:, 0]),
            [num_pillars, self.pillar_size]
        ).bool()
        key = key + self.pos_embedding.weight.unsqueeze(0).repeat(num_pillars, 1, 1)
        
        output = self.self_attn(src.features.unsqueeze(1), key, value, key_padding_mask)[0].squeeze(1)
        src = replace_feature(src, self.norm(output + src.features))
        
        return src

class SerializationManager(nn.Module):
    def __init__(self, template_path='../data/hilbert/curve_template_3d_rank_9_8_7_flip.pth'):
        """
        全局序列化管理器。
        职责：
        1. 维护巨大的预计算 Hilbert 索引模板。
        2. 接收多尺度坐标，计算每个 Batch 的 Gather/Scatter 索引。
        """
        super().__init__()
        
        # 1. 加载 Fused Template (生成的 1D Tensor)
        try:
            fused_template = torch.load(template_path)
            print(f"[SerializationManager] Loaded template from {template_path}, shape: {fused_template.shape}")
        except FileNotFoundError:
            raise FileNotFoundError(f"Template not found at {template_path}. Please run the generation script first.")
        
        # 注册为 Buffer (随模型移动到 GPU，不更新梯度)
        self.register_buffer('fused_template', fused_template)
        
        # 2. 定义每一层的物理尺寸 (Z_safe, Y, X)
        # ⚠️ 必须与生成脚本完全一致！
        self.level_shapes = [
            (17, 360, 360), # Lvl 0
            (9, 180, 180),  # Lvl 1
            (5, 90, 90)     # Lvl 2
        ]
        
        # 3. 计算每一层在大 Tensor 中的起始地址 (Address Offset)
        address_offsets = [0]
        current_offset = 0
        spatial_strides = []
        
        for (d, h, w) in self.level_shapes:
            size = d * h * w
            # 记录偏移
            current_offset += size
            address_offsets.append(current_offset)
            # 记录 stride (用于计算 linear index: z*HW + y*W + x)
            spatial_strides.append((h * w, w))
            
        # 去掉最后一个累加值，只保留起始位置
        self.register_buffer('address_offsets', torch.tensor(address_offsets[:-1], dtype=torch.long))
        # Strides 不需要是 Tensor，存为 List 即可 (或者 Tensor 也可以)
        self.spatial_strides = spatial_strides

    def get_fused_rank(self, coords_list):
        """
        计算所有点的全局 Rank (包含 Level 偏移 + Snake Flip)。
        不区分 Batch，仅进行查表。
        """
        all_ranks = []
        all_batch_ids = []
        
        for i, coords in enumerate(coords_list):
            # coords: (B, Z, Y, X)
            b = coords[:, 0].long()
            z = coords[:, 1].long()
            y = coords[:, 2].long()
            x = coords[:, 3].long()
            
            stride_hw, stride_w = self.spatial_strides[i]
            
            # 1. 计算线性坐标 (Linear Index within Level)
            local_linear_idx = z * stride_hw + y * stride_w + x
            
            # 2. 加上 Template 偏移 (Global Linear Index)
            # 这一步将坐标映射到 fused_template 的正确段落
            global_linear_idx = local_linear_idx + self.address_offsets[i]
            
            # 安全检查：防止越界 (如 z >= 17)
            # 正常情况下不应越界，这里 clamp 是为了鲁棒性
            global_linear_idx = global_linear_idx.clamp(max=self.fused_template.numel() - 1)
            
            # 3. 查表获取 Rank
            # 这个 Rank 已经是全局有序的 (Lvl0 < Lvl1 < Lvl2) 且 Lvl1 是 Flip 过的
            ranks = self.fused_template[global_linear_idx]
            
            all_ranks.append(ranks)
            all_batch_ids.append(b)

        # 将所有 Level 的结果拼起来
        flat_ranks = torch.cat(all_ranks)
        flat_batch_ids = torch.cat(all_batch_ids)
        
        return flat_ranks, flat_batch_ids

    def forward(self, coords_list, batch_size):
        """
        Args:
            coords_list: List[Tensor], 每个元素是 (N_lvl, 4) 的坐标
            batch_size: int
            
        Returns:
            dict: {
                'inds_curt_to_next': {0: tensor, 1: tensor ...}, # Gather Indices
                'inds_next_to_curt': {0: tensor, 1: tensor ...}  # Scatter Indices
            }
        """
        # 1. 获取所有点的 Rank
        # flat_ranks: [N_total]
        # flat_batch_ids: [N_total]
        flat_ranks, flat_batch_ids = self.get_fused_rank(coords_list)
        
        inds_curt_to_next = {}
        inds_next_to_curt = {}
        
        # 2. 按 Batch 处理
        # 由于我们需要返回每个 Batch 内部的排序索引，循环处理是最清晰的
        for b in range(batch_size):
            # Mask 出当前 Batch 的点
            mask = (flat_batch_ids == b)
            
            # 如果该 Batch 没有点 (极少见)，处理为空
            if not mask.any():
                inds_curt_to_next[b] = torch.tensor([], dtype=torch.long, device=flat_ranks.device)
                inds_next_to_curt[b] = torch.tensor([], dtype=torch.long, device=flat_ranks.device)
                continue

            # 取出当前 Batch 的 Ranks
            batch_ranks = flat_ranks[mask]
            
            # --- 核心排序 ---
            # argsort(ranks): 得到 Gather 索引 (将无序数据变成有序)
            # 因为 ranks 本身跨 Level 有序，所以这里直接 sort 就能实现 Lvl0 -> Lvl1 -> Lvl2
            sort_idx = torch.argsort(batch_ranks)
            
            # argsort(sort_idx): 得到 Scatter 索引 (还原顺序)
            restore_idx = torch.argsort(sort_idx)
            
            inds_curt_to_next[b] = sort_idx
            inds_next_to_curt[b] = restore_idx

        return {
            'inds_curt_to_next': inds_curt_to_next,
            'inds_next_to_curt': inds_next_to_curt
        }
    
class MSUniBackbone(nn.Module):
    def __init__(self, model_cfg, input_channels, grid_size, class_names, voxel_size, point_cloud_range, **kwargs):
        super().__init__()

        self.sparse_shape = grid_size[::-1] + [1, 0, 0]
        norm_fn = partial(nn.BatchNorm1d, eps=1e-3, momentum=0.01)
        dim = model_cfg.FEATURE_DIM
        
        unilayer = model_cfg.NUM_LAYERS
        unilvls = model_cfg.NUM_LEVELS
        uniblocks = model_cfg.NUM_BLOCKS
        encoder_type = model_cfg.ENCODER_TYPE
        decoder_type = model_cfg.DECODER_TYPE
        kernel = model_cfg.get("KERNEL_SIZE", [[3,3,3], [3,3,3], [3,3,3]])
        dilation = model_cfg.get("DILATION", [[1,1,1], [1,1,1], [1,1,1]])
        mixer = model_cfg.MIXER

        # [32] => [16]
        self.stem = spconv.SparseSequential(
            post_act_block(input_channels, dim, 3, norm_fn=norm_fn, padding=1, indice_key='subm1', conv_type='subm'),
            SparseBasicBlock(dim, dim, norm_fn=norm_fn, indice_key='stem'),
            SparseBasicBlock(dim, dim, norm_fn=norm_fn, indice_key='stem'),
            SparseBasicBlock(dim, dim, norm_fn=norm_fn, indice_key='stem'),
            post_act_block(dim, dim, (3, 1, 1), norm_fn=norm_fn, stride=(2, 1, 1), padding=0, indice_key='spconv1', conv_type='spconv'),
        )
        # [16] ==> [16, 8, 4] ==> [8]
        self.stage1 = MySparseSequential(
            MSUniBlock(
                dim, 
                unilayer[0], unilvls[0], uniblocks[0], 
                encoder_type, decoder_type, mixer,
                encoder_kernel=kernel, encoder_dilation=dilation,
                n_layer=0, 
                operator_cfg=model_cfg.OPERATOR
            ),
            norm_fn(dim),
            spconv.SparseConv3d(dim, dim, (3, 1, 1), stride=(2, 1, 1), padding=(1, 0, 0), bias=False, indice_key='s1_down'),
        )
        # [8] ==> [8, 4, 2] ==> [8]
        self.stage2 = MySparseSequential(
            MSUniBlock(
                dim, 
                unilayer[1], unilvls[1], uniblocks[1], 
                encoder_type, decoder_type, mixer,
                encoder_kernel=kernel, encoder_dilation=dilation,
                n_layer=4, 
                operator_cfg=model_cfg.OPERATOR
            ),
            norm_fn(dim),
            spconv.SparseConv3d(dim, dim, (1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1), bias=False, indice_key='s2_down'),
        )
        
        self.app = AttnPillarPool(dim, self.sparse_shape[0] // 4)
        self.manager = SerializationManager(template_path=model_cfg.TEMPLATE_PATH)

        self.num_point_features = dim
        self.init_weights()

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

    def forward(self, batch_dict):
        voxel_features = batch_dict['voxel_features']
        voxel_coords = batch_dict['voxel_coords']
        batch_size = batch_dict['batch_size']

        x = spconv.SparseConvTensor(
            features=voxel_features,
            indices=voxel_coords.int(),
            spatial_shape=self.sparse_shape,
            batch_size=batch_size
        )
        
        x = self.stem(x)
        x = self.stage1(x, manager=self.manager)
        x = self.stage2(x, manager=self.manager)
      
        x = self.app(x)
  
        batch_dict.update({
            'encoded_spconv_tensor': x,
            'encoded_spconv_tensor_stride': 2
        })
        return batch_dict