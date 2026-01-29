import torch
import os
import math

def get_bit_data(point_locs: torch.Tensor, bit: int) -> torch.Tensor:
    return (point_locs >> bit) & 1

def convert_to_z_order_index(point_locs: torch.Tensor, num_dims: int, num_bits: int) -> torch.Tensor:
    """
    计算 Z-order (Morton Code) 索引。
    原理：Bit Interleaving (位交错)
    例如 3D (z, y, x):  z_bit_i | y_bit_i | x_bit_i ...
    """
    device = point_locs.device
    num_points = point_locs.shape[0]
    
    # 结果容器
    morton_code = torch.zeros(num_points, dtype=torch.int64, device=device)
    
    # 将输入转为 int32 (通常足够，如果坐标很大需要 int64)
    coords = point_locs.long()

    # 核心：位交错 (Bit Interleaving)
    # 遍历每一位 (从低位到高位)
    for i in range(num_bits):
        # 提取当前位的值 (0 或 1)
        # mask = 1 << i
        
        for dim in range(num_dims):
            # 提取第 dim 个维度的第 i 位
            bit_val = (coords[:, dim] >> i) & 1
            
            # 将这个位移动到 Morton Code 的目标位置
            # 目标位置: i * num_dims + (num_dims - 1 - dim)
            # 注意：这里我们假设维度顺序是 z, y, x。
            # dim=0(z) 放高位还是低位取决于你想要的遍历顺序。
            # 通常习惯：x 变化最快(低位)，z 变化最慢(高位)。
            # point_locs 输入顺序是 [z, y, x]
            # dim 0->z, 1->y, 2->x
            # 我们希望 x 在最低位，所以 shift 应该是 i * num_dims + (num_dims - 1 - dim)
            
            target_pos = i * num_dims + (num_dims - 1 - dim)
            morton_code |= (bit_val << target_pos)

    return morton_code

def generate_fused_template_z_order():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Generating FUSED Z-ORDER template on {device}...")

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

        # 2. 计算局部 Rank (使用 Z-Order)
        # 注意：这里调用的是新写的 convert_to_z_order_index
        ranks = convert_to_z_order_index(point_locs, num_dims=3, num_bits=bit)

        # 3. 处理 Snake Flip (在局部范围内反转数值)
        # Z-order 也可以做 Snake Flip，这会让跨层连接处更平滑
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
    
    print(f"\nFinal Fused Z-Order Template Size: {fused_template.shape}")
    print(f"Total elements estimate: {360*360*17 + 180*180*9 + 90*90*5}")
    
    # 保存
    save_path = './data/curves/curve_template_3d_zorder_rank_9_8_7_flip.pth'
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(fused_template, save_path)
    print(f"Saved to {save_path}")

if __name__ == '__main__':
    generate_fused_template_z_order()