# dataset/dataset.py
import os
import numpy as np
import torch
from torch.utils.data import Dataset

class MultiSourceDataset(Dataset):
    """
    珠三角多源降水数据集
    - HRCLDAS (cldas)
    - DEM (topo)
    - 观测点插值网格 (obs)
    - Target (真实降水，可设置为 HRCLDAS 自身或观测融合后的降水)
    """
    def __init__(self, output_dir, split="train", transform=None):
        """
        :param data: 保存 .npy 文件的目录
        :param split_dataset.py: 数据划分 ('train'/'val'/'test')
        :param data.py: 数据增强/预处理函数 (可选)
        """
        self.data_dir = data
        self.split = split
        self.transform = transform

        # 加载预处理后的张量
        self.hrcldas = np.load(os.path.join(output_dir, "hrcldas_tensor.npy"))  # [T,H,W]
        self.obs = np.load(os.path.join(output_dir, "obs_tensor.npy"))          # [T,H,W]
        self.dem = np.load(os.path.join(output_dir, "dem_tensor.npy"))          # [H,W]

        # Target 设置为 HRCLDAS 或 obs，可以后续改为更复杂的融合数据
        self.target = self.hrcldas.copy()

        self.length = self.hrcldas.shape[0]

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        # 取出时间步数据
        cldas = self.hrcldas[idx]   # (H,W)
        obs = self.obs[idx]         # (H,W)
        topo = self.dem             # (H,W)
        target = self.target[idx]   # (H,W)

        # 创建观测掩膜 (观测值>0的地方为1)
        obs_mask = (obs > 0).astype(np.float32)
        
        # 转换为 Tensor 并增加通道维度
        cldas = torch.tensor(cldas, dtype=torch.float32).unsqueeze(0)   # [1,H,W]
        obs_values = torch.tensor(obs, dtype=torch.float32).unsqueeze(0) # [1,H,W]
        obs_mask = torch.tensor(obs_mask, dtype=torch.float32).unsqueeze(0) # [1,H,W]
        obs = torch.cat([obs_values, obs_mask], dim=0)  # [2,H,W] - 通道0:观测值, 通道1:掩膜
        topo = torch.tensor(topo, dtype=torch.float32).unsqueeze(0)     # [1,H,W]
        target = torch.tensor(target, dtype=torch.float32).unsqueeze(0) # [1,H,W]

        if self.transform:
            cldas, topo, obs, target = self.transform(cldas, topo, obs, target)

        return cldas, topo, obs, target
