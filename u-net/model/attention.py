import torch
import torch.nn as nn
import torch.nn.functional as F


class TopographicAttention(nn.Module):
    """地形注意力机制 - 专门处理地形对降水的影响"""

    def __init__(self, in_channels, topo_channels, out_channels):
        super(TopographicAttention, self).__init__()
        self.topo_conv = nn.Conv2d(topo_channels, in_channels, kernel_size=1)

        self.query_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.key_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.value_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x, topo):
        batch_size, C, H, W = x.size()
        topo_proj = self.topo_conv(topo)

        query = self.query_conv(x).view(batch_size, -1, H * W)          # [B, C_out, HW]
        key = self.key_conv(topo_proj).view(batch_size, -1, H * W)      # [B, C_out, HW]
        value = self.value_conv(topo_proj).view(batch_size, -1, H * W)  # [B, C_out, HW]

        energy = torch.bmm(query.transpose(1, 2), key)                  # [B, HW, HW]
        attention = F.softmax(energy, dim=-1)

        out = torch.bmm(value, attention.transpose(1, 2))               # [B, C_out, HW]
        out = out.view(batch_size, -1, H, W)

        return self.gamma * out + x


class CrossModalAttention(nn.Module):
    """跨模态注意力机制 - 处理不同数据源间的交互"""

    def __init__(self, in_channels1, in_channels2, out_channels):
        super(CrossModalAttention, self).__init__()
        self.query_conv = nn.Conv2d(in_channels1, out_channels, kernel_size=1)
        self.key_conv = nn.Conv2d(in_channels2, out_channels, kernel_size=1)
        self.value_conv = nn.Conv2d(in_channels2, out_channels, kernel_size=1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x1, x2):
        batch_size, C, H, W = x1.size()

        query = self.query_conv(x1).view(batch_size, -1, H * W).permute(0, 2, 1)  # [B, HW, C_out]
        key = self.key_conv(x2).view(batch_size, -1, H * W)                       # [B, C_out, HW]
        value = self.value_conv(x2).view(batch_size, -1, H * W)                   # [B, C_out, HW]

        energy = torch.bmm(query, key)                                           # [B, HW, HW]
        attention = F.softmax(energy, dim=-1)

        out = torch.bmm(value, attention.permute(0, 2, 1))                       # [B, C_out, HW]
        out = out.view(batch_size, -1, H, W)

        return self.gamma * out + x1
