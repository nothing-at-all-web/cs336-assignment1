import numpy as np
import torch

def get_batch(dataset: np.ndarray, batch_size: int, context_length: int, device: str = "cpu"):
    """从一维 token ID 数组中随机采样 batch。"""
    n = len(dataset)
    starts = np.random.randint(0, n - context_length, size=batch_size)
    x = np.stack([dataset[s : s + context_length] for s in starts])
    y = np.stack([dataset[s + 1 : s + context_length + 1] for s in starts])
    return (
        torch.from_numpy(x).long().to(device),
        torch.from_numpy(y).long().to(device),
    )