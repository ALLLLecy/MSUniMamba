import torch
import os
import math

def get_bit_data(point_locs: torch.Tensor, bit: int) -> torch.Tensor:
    return (point_locs >> bit) & 1

def convert_to_index(point_locs: torch.Tensor, num_dims: int, num_bits: int) -> torch.Tensor:
    """计算 Hilbert 索引"""
    device = point_locs.device
    point_locs = point_locs.type(torch.int32)

    # 1. Gray Code Transform
    fig_size = 1 << num_bits
    bit_pow = fig_size >> 1
    
    while bit_pow > 1:
        mask = bit_pow - 1
        for dim in range(num_dims):
            judge_invert = (point_locs[:, dim] & bit_pow) > 0
            point_locs[:, 0][judge_invert] ^= mask
            
            judge_exchange = ~judge_invert 
            to_flip = (point_locs[:, 0] ^ point_locs[:, dim]) & mask
            
            point_locs[:, 0][judge_exchange] ^= to_flip[judge_exchange]
            point_locs[:, dim][judge_exchange] ^= to_flip[judge_exchange]
        
        bit_pow >>= 1

    # 2. Combine into Gray Code
    gray_code = torch.zeros(point_locs.size(0), dtype=torch.int64, device=device)
    for bit_current in range(num_bits):
        bit_data = get_bit_data(point_locs, bit_current)
        for dim in range(num_dims):
            dim_shift = num_dims - 1 - dim
            gray_code += bit_data[:, dim].long() << (bit_current * num_dims + dim_shift)

    # 3. Gray Code -> Binary Index
    shift = 2 ** (int(torch.ceil(torch.log2(torch.tensor(num_dims * num_bits)))) - 1)
    while shift > 0:
        gray_code ^= (gray_code >> shift)
        shift >>= 1
    
    return gray_code

def generate_fused_template():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Generating FUSED template on {device}...")

    # [H, W, D] -> 对应输入特征的 spatial shape
    # Z 轴范围会 +1 以防止越界
    configs = [
        # Level 0: [360, 360, 16], Bit 9, Order: Normal
        {'shape': (360, 360, 16), 'bit': 9, 'flip': False},
        
        # Level 1: [180, 180, 8],  Bit 8, Order: Reverse (Snake)
        {'shape': (180, 180, 8),  'bit': 8, 'flip': True},
        
        # Level 2: [90, 90, 4],    Bit 7, Order: Normal
        {'shape': (90, 90, 4),    'bit': 7, 'flip': False},
    ]

    all_ranks_list = []
    
    # 这里的 Offset 是指 Rank 的数值偏移，确保 Level 之间数值不重叠
    global_rank_value_offset = 0 

    for i, cfg in enumerate(configs):
        H, W, D = cfg['shape']
        bit = cfg['bit']
        do_flip = cfg['flip']
        
        # Z 轴范围 + 1
        D_safe = D + 1
        
        print(f"Processing Level {i}: Grid({D_safe}, {H}, {W})...")

        # 1. 生成该 Level 的全量网格 (Linear Index 顺序: z, y, x)
        zs = torch.arange(D_safe, device=device)
        ys = torch.arange(H, device=device)
        xs = torch.arange(W, device=device)
        
        # indexing='ij' 保证 flatten 后的顺序是 z 先变还是 x 先变
        # 我们期望 linear_idx = z*H*W + y*W + x
        # 所以 meshgrid 应该是 (z, y, x)
        grid_z, grid_y, grid_x = torch.meshgrid(zs, ys, xs, indexing='ij')
        
        point_locs = torch.stack([
            grid_z.flatten(), 
            grid_y.flatten(), 
            grid_x.flatten()
        ], dim=1)

        # 2. 计算局部 Rank
        ranks = convert_to_index(point_locs, num_dims=3, num_bits=bit)

        # 3. 处理 Snake Flip (在局部范围内反转数值)
        if do_flip:
            max_local_rank = ranks.max()
            ranks = max_local_rank - ranks
            print(f"  > Level {i} Flipped.")

        # 4. 加上全局数值偏移 (Global Value Offset)
        # 这一步保证了 Lvl 0 的所有 rank < Lvl 1 的所有 rank
        ranks = ranks + global_rank_value_offset
        
        # 更新偏移量 (当前最大值 + 1)
        global_rank_value_offset = ranks.max().item() + 1
        
        # 5. 加入列表 (稍后物理拼接)
        all_ranks_list.append(ranks.cpu())
        
        print(f"  > Level {i} done. Size: {ranks.numel()}. Rank Range: [{ranks.min()}, {ranks.max()}]")

    # 6. 物理拼接成一个巨大的 1D Tensor
    fused_template = torch.cat(all_ranks_list, dim=0)
    
    print(f"\nFinal Fused Template Size: {fused_template.shape}")
    print(f"Total elements estimate: {360*360*17 + 180*180*9 + 90*90*5}")
    
    # 保存
    save_path = './data/hilbert/curve_template_3d_rank_9_8_7_flip.pth'
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(fused_template, save_path)
    print(f"Saved to {save_path}")

if __name__ == '__main__':
    generate_fused_template()