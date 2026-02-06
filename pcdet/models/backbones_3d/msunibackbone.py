import torch
import torch.nn as nn
from functools import partial
from ...utils.spconv_utils import replace_feature, spconv
from .spconv_backbone import post_act_block, SparseBasicBlock
from ...utils.spconv_utils import replace_feature
from ..model_utils.msuni_utils import MSUniBlock, reset_global_layer_id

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
        self.norm = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, 8, batch_first=True)
        self.pos_embedding = nn.Embedding(pillar_size, dim)
        nn.init.normal_(self.pos_embedding.weight, std=.01)

    def forward(self, x):
        unique_coords, batch_win_inds = torch.unique(x.indices[:, [0, 2, 3]], return_inverse=True, dim=0)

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

        masked_key = key.clone()
        if key_padding_mask.any():
             masked_key = masked_key.masked_fill(key_padding_mask.unsqueeze(-1), -float('inf'))

        src = masked_key.max(dim=1).values
        src[src == -float('inf')] = 0.0

        key = key + self.pos_embedding.weight.unsqueeze(0).repeat(num_pillars, 1, 1)
        
        output = self.self_attn(src.unsqueeze(1), key, value, key_padding_mask)[0].squeeze(1)
        output = self.norm(output + src)

        out_indices = torch.cat([
            unique_coords[:, 0:1], 
            torch.zeros(num_pillars, 1, device=unique_coords.device, dtype=unique_coords.dtype), 
            unique_coords[:, 1:3]], 
            dim=1).int()
        
        out_shape = [1] + list(x.spatial_shape[1:])
        out = spconv.SparseConvTensor(
            features=output,
            indices=out_indices,
            spatial_shape=out_shape,
            batch_size=x.batch_size
        )
        
        return out

class SerializationManager(nn.Module):
    def __init__(self, template_paths, orders):
        """
        全局序列化管理器 (支持单/双/多曲线动态配置)。
        
        Args:
            template_paths (str or list): 
                - 如果是 str: 表示所有 orders 都共享这一个模板文件。
                - 如果是 list: 必须与 unique(orders) 对应，或者与 orders 长度一致。
            orders (list): 
                - 配置文件中的 ORDERS 列表，例如 ["h", "z"] 或 ["h", "h"]。
                - 这里我们需要提取出所有唯一的 key (如 'h', 'z') 并加载对应的模板。
        """
        super().__init__()
        
        # --- 1. 动态解析路径映射 ---
        # 目标：构建一个字典 { 'h': path_to_h, 'z': path_to_z }
        path_map = {}
        
        if isinstance(template_paths, str):
            # 情况 A: 单路径输入 (做消融实验时常用)
            # TEMPLATE_PATH: "hilbert.pth"
            # ORDERS: ["h", "h"]
            # 逻辑：所有出现的 order key 都指向同一个文件
            unique_keys = set(orders)
            for key in unique_keys:
                path_map[key] = template_paths
                
        elif isinstance(template_paths, list):
            # 情况 B: 多路径输入
            # TEMPLATE_PATH: ["hilbert.pth", "zorder.pth"]
            # ORDERS: ["h", "z"]
            assert len(template_paths) == len(orders), \
                f"Mismatch: len(template_paths)={len(template_paths)} vs len(orders)={len(orders)}"
            
            for key, path in zip(orders, template_paths):
                # 允许重复定义 (如 ["h", "z"], ["path_h", "path_z"])
                # 后面的会覆盖前面的，但在 zip 逻辑下是一一对应的，没问题
                path_map[key] = path
        else:
            raise TypeError("template_paths must be str or list")

        # --- 2. 动态加载并注册 Buffer ---
        self.available_orders = []
        
        for key, path in path_map.items():
            try:
                template = torch.load(path)
                print(f"[SerializationManager] Loaded template for order '{key}' from {path}, shape: {template.shape}")
            except FileNotFoundError:
                raise FileNotFoundError(f"Template for order '{key}' not found at {path}.")
            
            # 动态注册 Buffer
            # 例如 key='h' -> 注册 self.template_h
            # 例如 key='z' -> 注册 self.template_z
            buffer_name = f"template_{key}"
            self.register_buffer(buffer_name, template)
            self.available_orders.append(key)
        
        # --- 3. 定义物理尺寸 (通用配置) ---
        self.level_shapes = [
            (17, 360, 360), # Lvl 0
            (9, 180, 180),  # Lvl 1
            (5, 90, 90)     # Lvl 2
        ]
        
        address_offsets = [0]
        current_offset = 0
        spatial_strides = []
        
        for (d, h, w) in self.level_shapes:
            size = d * h * w
            current_offset += size
            address_offsets.append(current_offset)
            spatial_strides.append((h * w, w))
            
        self.register_buffer('address_offsets', torch.tensor(address_offsets[:-1], dtype=torch.long))
        self.spatial_strides = spatial_strides

    def get_fused_rank(self, coords_list, order):
        """
        根据 orders 动态获取对应的模板并查表
        """
        # 动态获取 Buffer: self.template_{order}
        buffer_name = f"template_{order}"
        
        if not hasattr(self, buffer_name):
            raise ValueError(
                f"Order '{order}' was requested but not loaded. "
                f"Available orders: {self.available_orders}"
            )
            
        target_template = getattr(self, buffer_name)

        all_ranks = []
        all_batch_ids = []
        
        for i, coords in enumerate(coords_list):
            b = coords[:, 0].long()
            z = coords[:, 1].long()
            y = coords[:, 2].long()
            x = coords[:, 3].long()
            
            stride_hw, stride_w = self.spatial_strides[i]
            
            local_linear_idx = z * stride_hw + y * stride_w + x
            global_linear_idx = local_linear_idx + self.address_offsets[i]
            
            # 使用动态获取的模板查表
            global_linear_idx = global_linear_idx.clamp(max=target_template.numel() - 1)
            ranks = target_template[global_linear_idx]
            
            all_ranks.append(ranks)
            all_batch_ids.append(b)

        flat_ranks = torch.cat(all_ranks)
        flat_batch_ids = torch.cat(all_batch_ids)
        
        return flat_ranks, flat_batch_ids

    def forward(self, coords_list, batch_size, order):
        """
        Args:
            order: str, 当前这一层需要使用的曲线类型 (如 'h', 'z')
        """
        flat_ranks, flat_batch_ids = self.get_fused_rank(coords_list, order=order)
        
        inds_curt_to_next = {}
        inds_next_to_curt = {}
        
        for b in range(batch_size):
            mask = (flat_batch_ids == b)
            
            if not mask.any():
                inds_curt_to_next[b] = torch.tensor([], dtype=torch.long, device=flat_ranks.device)
                inds_next_to_curt[b] = torch.tensor([], dtype=torch.long, device=flat_ranks.device)
                continue

            batch_ranks = flat_ranks[mask]
            
            sort_idx = torch.argsort(batch_ranks)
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

        reset_global_layer_id()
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
        window_shape = model_cfg.get("WINDOW_SHAPE", [[16,16,16], [16,16,16]])
        group_size = model_cfg.get("GROUP_SIZE", [2048, 2048])
        shift = model_cfg.get("SHIFT", [False, False])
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
                window_shape=window_shape[0], group_size=group_size[0], shift=shift[0],
                n_layer=0, 
                orders=model_cfg.ORDERS, operator_cfg=model_cfg.OPERATOR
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
                window_shape=window_shape[1], group_size=group_size[1], shift=shift[1],
                n_layer=4, 
                orders=model_cfg.ORDERS, operator_cfg=model_cfg.OPERATOR
            ),
            norm_fn(dim),
            spconv.SparseConv3d(dim, dim, (1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1), bias=False, indice_key='s2_down'),
        )
        
        self.app = AttnPillarPool(dim, self.sparse_shape[0] // 4)
        self.manager = SerializationManager(template_paths=model_cfg.TEMPLATE_PATH, orders=model_cfg.ORDERS)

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