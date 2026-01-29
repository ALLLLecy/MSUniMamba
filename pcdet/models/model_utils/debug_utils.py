import torch
import os
import shutil
import numpy as np

class TensorDebugger:
    def __init__(self, debug_dir="./debug_snapshots", active=True):
        """
        Args:
            debug_dir: 保存 tensor 的临时目录
            active: 是否开启调试
        """
        self.debug_dir = debug_dir
        self.active = active
        self.step_counter = {}
        
        # 如果是 Run 1 (目录不存在)，创建目录
        # 如果是 Run 2 (目录已存在)，则保持不动，用于读取
        if self.active and not os.path.exists(self.debug_dir):
            os.makedirs(self.debug_dir, exist_ok=True)
            self.mode = "save"
            print(f"\n[DEBUGGER] Mode: SAVE (Saving tensors to {self.debug_dir})")
        else:
            self.mode = "compare"
            print(f"\n[DEBUGGER] Mode: COMPARE (Comparing against {self.debug_dir})")

        self.step_counter = {} # 防止同一个位置在一个 batch 内多次调用

    def check(self, x, layer_name):
        """
        Args:
            x: spconv.SparseConvTensor or torch.Tensor
            layer_name: 当前检查点的名字 (如 'layer0_input', 'mixer_output')
        """
        if not self.active:
            return

        # 为了避免存爆硬盘，我们只追踪第一次 forward 的数据
        # 使用 global_step 计数或者简单的只允许调用一次
        if layer_name in self.step_counter:
            return 
        self.step_counter[layer_name] = True

        file_path = os.path.join(self.debug_dir, f"{layer_name}.pth")

        # --- 提取数据 ---
        # 统一转为 CPU 上的 Dict
        data_pack = {}
        if hasattr(x, 'features'): # spconv.SparseConvTensor
            data_pack['type'] = 'spconv'
            data_pack['features'] = x.features.detach().cpu()
            data_pack['indices'] = x.indices.detach().cpu()
            # 记录 spatial_shape 防止形状对不上
            data_pack['shape'] = str(x.spatial_shape) 
        elif isinstance(x, torch.Tensor):
            data_pack['type'] = 'tensor'
            data_pack['features'] = x.detach().cpu()
        elif isinstance(x, list): # List[SparseConvTensor]
            data_pack['type'] = 'list'
            data_pack['len'] = len(x)
            for i, item in enumerate(x):
                data_pack[f'feat_{i}'] = item.features.detach().cpu()
                data_pack[f'ind_{i}'] = item.indices.detach().cpu()
        else:
            print(f"[DEBUG] Warning: Unknown type {type(x)} at {layer_name}")
            return

        # --- 分支逻辑 ---
        if self.mode == "save":
            torch.save(data_pack, file_path)
            print(f"[DEBUG SAVE] Saved {layer_name}")
            
        elif self.mode == "compare":
            if not os.path.exists(file_path):
                print(f"[DEBUG FAIL] Reference file not found for {layer_name}")
                return

            ref_data = torch.load(file_path)
            
            print(f"--- Checking {layer_name} ---")
            
            # 1. 检查类型
            if ref_data['type'] != data_pack['type']:
                print(f"❌ TYPE Mismatch! Ref: {ref_data['type']}, Curr: {data_pack['type']}")
                exit(1)

            # 2. spconv 对比逻辑
            if data_pack['type'] == 'spconv':
                ref_ind = ref_data['indices']
                cur_ind = data_pack['indices']
                
                # --- 新增：先排序再对比 ---
                # 按照 (Batch, Z, Y, X) 的顺序进行词典排序
                # 1. 获取排序索引
                # 技巧：把 int32 坐标转成一个大的 int64/128 数值进行排序，或者用 lexsort
                # 这里简单处理：使用 PyTorch 的 stable sort
                
                def get_sort_order(indices):
                    # indices: [N, 4] -> b, z, y, x
                    # 赋予不同权重进行排序
                    # 假设 shape 不会超过 2048 (11bit)
                    # val = b*2^40 + z*2^30 + y*2^20 + x
                    # 为了简单，直接用 lexsort 逻辑 (从最后一列往前排)
                    # Pytorch 还没有直接的 lexsort，我们可以转到 CPU numpy 做，或者多轮 stable sort
                    b = indices[:, 0]
                    z = indices[:, 1]
                    y = indices[:, 2]
                    x = indices[:, 3]
                    # 优先级 x < y < z < b (b 权重最大，最后排)
                    # 必须用 stable=True
                    perm = torch.arange(indices.shape[0], device=indices.device)
                    perm = perm[x.sort(stable=True)[1]]
                    perm = perm[y[perm].sort(stable=True)[1]]
                    perm = perm[z[perm].sort(stable=True)[1]]
                    perm = perm[b[perm].sort(stable=True)[1]]
                    return perm

                ref_perm = get_sort_order(ref_ind)
                cur_perm = get_sort_order(cur_ind)
                
                # 重排 indices 和 features
                ref_ind_sorted = ref_ind[ref_perm]
                cur_ind_sorted = cur_ind[cur_perm]
                
                ref_feat_sorted = ref_data['features'][ref_perm]
                cur_feat_sorted = data_pack['features'][cur_perm]
                
                # --- 开始对比排序后的数据 ---
                ind_diff = (ref_ind_sorted != cur_ind_sorted).sum()
                if ind_diff > 0:
                    print(f"❌ GEOMETRY Mismatch! Even after sorting, indices differ.")
                    exit(1)
                else:
                    print(f"✅ Indices Match (After Sorting). -> 确认仅仅是乱序问题")
                    
                # 对比排序后的特征
                self._compare_features(ref_feat_sorted, cur_feat_sorted, layer_name + "_sorted")

            # 3. List 对比逻辑
            elif data_pack['type'] == 'list':
                for i in range(data_pack['len']):
                    self._compare_features(ref_data[f'feat_{i}'], data_pack[f'feat_{i}'], f"{layer_name}_idx{i}")
            
            # 4. Standard Tensor Comparison Logic [ADDED THIS BLOCK]
            elif data_pack['type'] == 'tensor':
                self._compare_features(ref_data['features'], data_pack['features'], layer_name)

    def check_module_weights(self, module, module_name):
        """
        [新增功能] 检查子模块的参数 (Weights, Bias) 和 缓冲 (Running Mean/Var)
        Args:
            module: nn.Module (例如 self.stem, self.app)
            module_name: 名字 (例如 'stem_weights')
        """
        if not self.active: return
        
        # 防止重复保存 (每个 epoch/batch 只存一次)
        if module_name in self.step_counter: return
        self.step_counter[module_name] = True

        file_path = os.path.join(self.debug_dir, f"{module_name}.pth")
        
        # 1. 提取所有参数和Buffer
        # state_dict 包含 parameters (weight, bias) 和 buffers (running_mean, running_var)
        current_state = {k: v.detach().cpu() for k, v in module.state_dict().items()}

        if self.mode == "save":
            torch.save(current_state, file_path)
            print(f"[DEBUG SAVE] Saved Weights: {module_name}")
            
        elif self.mode == "compare":
            if not os.path.exists(file_path):
                print(f"[DEBUG FAIL] Reference weights not found for {module_name}")
                return

            ref_state = torch.load(file_path)
            print(f"--- Checking Weights: {module_name} ---")
            
            # 检查 Key 是否一致
            if ref_state.keys() != current_state.keys():
                print(f"❌ StateDict Keys Mismatch!")
                print(f"   Ref: {ref_state.keys()}")
                print(f"   Cur: {current_state.keys()}")
                exit(1)
            
            all_match = True
            for key in ref_state.keys():
                ref_param = ref_state[key]
                cur_param = current_state[key]
                
                # 检查形状
                if ref_param.shape != cur_param.shape:
                    print(f"❌ Shape Mismatch at {key}!")
                    all_match = False
                    continue
                
                # 检查数值
                diff = (ref_param - cur_param).abs()
                max_diff = diff.max().item()
                
                # 权重必须严格一致，容忍度极低 (1e-6)
                if max_diff > 1e-6:
                    print(f"❌ Param Mismatch at [{key}]")
                    print(f"   Max Diff: {max_diff:.8f}")
                    print(f"   Ref Mean: {ref_param.float().mean():.6f}")
                    print(f"   Cur Mean: {cur_param.float().mean():.6f}")
                    all_match = False
                # else:
                #     # 如果完全一样，就不打印了，避免刷屏
                #     pass

            if all_match:
                print(f"✅ All Parameters & Buffers Match.")
            else:
                print(f"!!! Weights Divergence Detected. Stopping.")
                exit(1)

    def _compare_features(self, ref, cur, name):
        """对比特征数值"""
        # 形状检查
        if ref.shape != cur.shape:
            print(f"❌ SHAPE Mismatch at {name}! Ref: {ref.shape}, Cur: {cur.shape}")
            exit(1)
            
        diff = (ref - cur).abs()
        max_diff = diff.max().item()
        mean_diff = diff.mean().item()
        
        # 设置容忍度 (FP32 通常 1e-6, 考虑到 atomicAdd 可能到 1e-4)
        threshold = 1e-5 
        
        if max_diff > threshold:
            print(f"❌ FEATURES Mismatch at {name}!")
            print(f"   Max Diff: {max_diff:.8f}")
            print(f"   Mean Diff: {mean_diff:.8f}")
            # 找到最大差异的位置
            idx = torch.argmax(diff).item()
            # 转成多维坐标
            idx_tuple = np.unravel_index(idx, ref.shape)
            print(f"   At index {idx_tuple}: Ref={ref.view(-1)[idx]:.8f}, Cur={cur.view(-1)[idx]:.8f}")
            
            # 严重错误直接退出，微小错误继续
            if max_diff > 1e-3:
                print("   !!! Divergence is too large. Stopping.")
                exit(1)
        else:
            print(f"✅ Features Match (Max Diff: {max_diff:.2e})")

# 全局单例 (方便你在不同文件中直接 import 使用)
# 在第一次 import 时初始化
debugger = TensorDebugger(debug_dir="./debug_consistency_check", active=True)