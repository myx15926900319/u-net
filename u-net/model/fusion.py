import torch
import torch.nn as nn


class GatedFusion(nn.Module):
    """门控融合机制 - 自适应融合不同来源的特征"""

    def __init__(self, in_channels1, in_channels2, out_channels):
        super(GatedFusion, self).__init__()
        self.conv1 = nn.Conv2d(in_channels1, out_channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(in_channels2, out_channels, kernel_size=3, padding=1)
        self.gate_conv = nn.Conv2d(out_channels * 2, out_channels, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x1, x2):
        x1_proj = self.conv1(x1)
        x2_proj = self.conv2(x2)

        gate_input = torch.cat([x1_proj, x2_proj], dim=1)
        gate = self.sigmoid(self.gate_conv(gate_input))

        fused = gate * x1_proj + (1 - gate) * x2_proj
        return fused
