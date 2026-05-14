import torch
import os
import json
import numpy as np
from datetime import datetime
from typing import Optional, Dict, Any

def save_training_gt_data(
    action_gts: torch.Tensor,
    fast_action_gts: Optional[torch.Tensor] = None,
    action_mask: Optional[torch.Tensor] = None,
    timesteps: Optional[torch.Tensor] = None,
    fast_timesteps: Optional[torch.Tensor] = None,
    ctrl_freqs: Optional[torch.Tensor] = None,
    fast_ctrl_freqs: Optional[torch.Tensor] = None,
    batch_idx: int = 0,
    epoch: int = 0,
    save_dir: str = "gt_data",
    save_format: str = "npz",
    max_batches_per_epoch: int = 100
):
    """
    保存训练过程中用于计算loss的ground truth数据
    
    Args:
        action_gts: 主要的action ground truth数据 (B, H, C)
        fast_action_gts: 快速action ground truth数据 (B, H, C), 可选
        action_mask: action mask数据 (B, H, C), 可选
        timesteps: 时间步数据 (B, 1), 可选
        fast_timesteps: 快速时间步数据 (B, 1), 可选
        ctrl_freqs: 控制频率数据, 可选
        fast_ctrl_freqs: 快速控制频率数据, 可选
        batch_idx: 当前batch索引
        epoch: 当前epoch
        save_dir: 保存目录
        save_format: 保存格式 ("npz", "pt", "json")
        max_batches_per_epoch: 每个epoch最多保存的batch数量
    """
    
    # 创建保存目录
    os.makedirs(save_dir, exist_ok=True)
    
    # 限制保存的batch数量以避免存储过多数据
    if batch_idx >= max_batches_per_epoch:
        return
    
    # 准备保存的数据
    save_data = {}
    
    # 转换为numpy数组用于保存
    if isinstance(action_gts, torch.Tensor):
        save_data['action_gts'] = action_gts.detach().cpu().numpy()
        save_data['action_gts_shape'] = list(action_gts.shape)
    
    if fast_action_gts is not None:
        save_data['fast_action_gts'] = fast_action_gts.detach().cpu().numpy()
        save_data['fast_action_gts_shape'] = list(fast_action_gts.shape)
    
    if action_mask is not None:
        save_data['action_mask'] = action_mask.detach().cpu().numpy()
        save_data['action_mask_shape'] = list(action_mask.shape)
    
    if timesteps is not None:
        save_data['timesteps'] = timesteps.detach().cpu().numpy()
    
    if fast_timesteps is not None:
        save_data['fast_timesteps'] = fast_timesteps.detach().cpu().numpy()
    
    if ctrl_freqs is not None:
        save_data['ctrl_freqs'] = ctrl_freqs.detach().cpu().numpy()
    
    if fast_ctrl_freqs is not None:
        save_data['fast_ctrl_freqs'] = fast_ctrl_freqs.detach().cpu().numpy()
    
    # 添加元数据
    save_data['metadata'] = {
        'batch_idx': batch_idx,
        'epoch': epoch,
        'timestamp': datetime.now().isoformat(),
        'batch_size': action_gts.shape[0] if isinstance(action_gts, torch.Tensor) else 0,
        'has_fast_action': fast_action_gts is not None,
        'has_action_mask': action_mask is not None
    }
    
    # 生成文件名
    filename = f"gt_data_epoch_{epoch:04d}_batch_{batch_idx:04d}"
    
    # 根据格式保存
    if save_format == "npz":
        filepath = os.path.join(save_dir, f"{filename}.npz")
        np.savez_compressed(filepath, **save_data)
    
    elif save_format == "pt":
        filepath = os.path.join(save_dir, f"{filename}.pt")
        torch.save(save_data, filepath)
    
    elif save_format == "json":
        # JSON格式只保存元数据和形状信息，不保存实际数据
        json_data = {
            'metadata': save_data['metadata'],
            'shapes': {k: v for k, v in save_data.items() if k.endswith('_shape')}
        }
        filepath = os.path.join(save_dir, f"{filename}.json")
        with open(filepath, 'w') as f:
            json.dump(json_data, f, indent=2)
    
    print(f"GT data saved to: {filepath}")


def load_gt_data(filepath: str) -> Dict[str, Any]:
    """
    加载保存的GT数据
    
    Args:
        filepath: 文件路径
        
    Returns:
        加载的数据字典
    """
    if filepath.endswith('.npz'):
        data = np.load(filepath, allow_pickle=True)
        return {key: data[key] for key in data.files}
    
    elif filepath.endswith('.pt'):
        return torch.load(filepath)
    
    elif filepath.endswith('.json'):
        with open(filepath, 'r') as f:
            return json.load(f)
    
    else:
        raise ValueError(f"Unsupported file format: {filepath}")


# 在训练循环中的使用示例
# def modified_training_step(self, batch_data, batch_idx, epoch):
#     """
#     修改后的训练步骤，包含GT数据保存
#     """
#     # ... 原有的训练代码 ...
    
#     if self.training:
#         # Sample noise that we'll add to the actions
#         noise = torch.randn(action_gts.shape, dtype=action_gts.dtype, device=action_gts.device)
#         timesteps = torch.randint(0, self.num_train_timestamps, (B, 1), device=action_gts.device).long()
        
#         # 保存GT数据
#         save_training_gt_data(
#             action_gts=action_gts,
#             fast_action_gts=fast_action_gts if hasattr(self, 'fast_slow') and self.fast_slow is not None else None,
#             action_mask=action_mask,
#             timesteps=timesteps,
#             ctrl_freqs=ctrl_freqs,
#             batch_idx=batch_idx,
#             epoch=epoch,
#             save_dir="training_gt_data",
#             save_format="npz",  # 可选 "npz", "pt", "json"
#             max_batches_per_epoch=50  # 限制每个epoch保存的batch数量
#         )
        
#         # ... 继续原有的训练逻辑 ...