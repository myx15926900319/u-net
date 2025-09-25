# losses/observation_loss.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class ObservationConstrainedLoss(nn.Module):
    """
    基于观测点约束的损失函数
    - 基础损失 (MSE)
    - 观测约束损失 (预测与观测网格点差异)
    """
    def __init__(self, alpha=0.7):
        super(ObservationConstrainedLoss, self).__init__()
        self.alpha = alpha
        self.mse = nn.MSELoss()

    def forward(self, preds, targets, obs_maps=None, mask=None):
        """
        :param preds: 模型预测 [B,1,H,W]
        :param targets: 真实值 [B,1,H,W]
        :param obs_maps: 观测点网格数据 [B,1,H,W] (可选)
        :param mask: 观测点掩膜 [B,1,H,W] (1 表示有观测, 0 表示无)
        """
        # 基础损失
        base_loss = self.mse(preds, targets)

        obs_loss = 0.0
        if obs_maps is not None and mask is not None:
            # 只在有观测的网格点约束
            diff = (preds - obs_maps) ** 2
            masked_diff = diff * mask
            obs_loss = masked_diff.sum() / (mask.sum() + 1e-6)

        return self.alpha * base_loss + (1 - self.alpha) * obs_loss
