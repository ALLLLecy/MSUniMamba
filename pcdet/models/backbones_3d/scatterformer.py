import torch
import torch.nn as nn
from functools import partial
from ...utils.spconv_utils import replace_feature, spconv
from .spconv_backbone import post_act_block, SparseBasicBlock
from ...utils.spconv_utils import replace_feature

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
    

class ScatterFormer(nn.Module):

    def __init__(self, model_cfg, input_channels, grid_size, **kwargs):
        super().__init__()

        self.sparse_shape = grid_size[::-1] + [1, 0, 0]
        norm_fn = partial(nn.BatchNorm1d, eps=1e-3, momentum=0.01)

        dim = model_cfg.FEATURE_DIM

        self.cpe = spconv.SparseSequential(
            post_act_block(input_channels, dim, 3, norm_fn=norm_fn, padding=1, indice_key='subm1', conv_type='subm'),
            SparseBasicBlock(dim, dim, norm_fn=norm_fn, indice_key='stem'),
            SparseBasicBlock(dim, dim, norm_fn=norm_fn, indice_key='stem'),
            SparseBasicBlock(dim, dim, norm_fn=norm_fn, indice_key='stem'),
            post_act_block(dim, dim, (3, 1, 1), norm_fn=norm_fn, stride=(2, 1, 1), padding=0, indice_key='spconv1', conv_type='spconv'),
        )

        self.shared_fusion = post_act_block(dim, dim, 3, norm_fn=norm_fn, stride=2, padding=1, indice_key='fusion', conv_type='spconv')

        self.app = AttnPillarPool(dim, self.sparse_shape[0]//4)
        self.num_point_features = dim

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
        
        
        x = self.cpe(x)
        x = self.shared_fusion(x)
      
        x = self.app(x)
  
        batch_dict.update({
            'encoded_spconv_tensor': x,
            'encoded_spconv_tensor_stride': 2
        })
        return batch_dict