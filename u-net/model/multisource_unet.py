import torch
import torch.nn as nn
from .unet_blocks import DoubleConv, DownBlock, UpBlock
from .attention import TopographicAttention, CrossModalAttention
from .fusion import GatedFusion


class MultiSourceUNet(nn.Module):
    """多源数据融合的U-Net模型"""

    def __init__(self, n_classes=1, bilinear=True):
        super(MultiSourceUNet, self).__init__()
        self.n_classes = n_classes
        self.bilinear = bilinear

        # CLDAS分支编码器
        self.cldas_inc = DoubleConv(1, 64)
        self.cldas_down1 = DownBlock(64, 128)
        self.cldas_down2 = DownBlock(128, 256)
        self.cldas_down3 = DownBlock(256, 512)
        self.cldas_down4 = DownBlock(512, 1024)

        # 地形分支编码器
        self.topo_inc = DoubleConv(1, 64)
        self.topo_down1 = DownBlock(64, 128)
        self.topo_down2 = DownBlock(128, 256)
        self.topo_down3 = DownBlock(256, 512)
        self.topo_down4 = DownBlock(512, 1024)

        # 观测分支编码器 
        self.obs_inc = DoubleConv(2, 64)
        self.obs_down1 = DownBlock(64, 128)
        self.obs_down2 = DownBlock(128, 256)
        self.obs_down3 = DownBlock(256, 512)
        self.obs_down4 = DownBlock(512, 1024)

        # 地形注意力模块 (各层级)
        self.topo_attn1 = TopographicAttention(64, 64, 64)
        self.topo_attn2 = TopographicAttention(128, 128, 128)
        self.topo_attn3 = TopographicAttention(256, 256, 256)
        self.topo_attn4 = TopographicAttention(512, 512, 512)

        # 跨模态注意力模块 (CLDAS与观测)
        self.cross_attn1 = CrossModalAttention(128, 128, 128)
        self.cross_attn2 = CrossModalAttention(256, 256, 256)
        self.cross_attn3 = CrossModalAttention(512, 512, 512)
        self.cross_attn4 = CrossModalAttention(1024, 1024, 1024)

        # 门控融合模块
        self.gate1 = GatedFusion(128, 128, 128)
        self.gate2 = GatedFusion(256, 256, 256)
        self.gate3 = GatedFusion(512, 512, 512)
        self.gate4 = GatedFusion(1024, 1024, 1024)

        # 解码器
        factor = 2 if bilinear else 1
        self.up1 = UpBlock(1024, 512 // factor, bilinear)
        self.up2 = UpBlock(512, 256 // factor, bilinear)
        self.up3 = UpBlock(256, 128 // factor, bilinear)
        self.up4 = UpBlock(128, 64, bilinear)

        # 输出层
        self.outc = nn.Conv2d(64, n_classes, kernel_size=1)
        self.softplus = nn.Softplus()  # 适合降水数据的激活函数

    def forward(self, cldas, topography, observations):
        """
        前向传播
        cldas: CLDAS降水数据 [B, 1, H, W]
        topography: 地形数据 [B, 1, H, W]
        observations: 观测数据 [B, 1, H, W] (通道0: 观测值, 通道1: 掩膜)
        """
        # 编码器路径 - 提取各源数据的特征
        # CLDAS分支
        cldas1 = self.cldas_inc(cldas)
        cldas2 = self.cldas_down1(cldas1)
        cldas3 = self.cldas_down2(cldas2)
        cldas4 = self.cldas_down3(cldas3)
        cldas5 = self.cldas_down4(cldas4)

        # 地形分支
        topo1 = self.topo_inc(topography)
        topo2 = self.topo_down1(topo1)
        topo3 = self.topo_down2(topo2)
        topo4 = self.topo_down3(topo3)
        topo5 = self.topo_down4(topo4)

        # 观测分支
        obs1 = self.obs_inc(observations)
        obs2 = self.obs_down1(obs1)
        obs3 = self.obs_down2(obs2)
        obs4 = self.obs_down3(obs3)
        obs5 = self.obs_down4(obs4)

        # 多源融合路径 - 在各层级应用注意力机制和门控融合
        # 第一层级融合
        cldas_topo1 = self.topo_attn1(cldas1, topo1)  # 地形注意力修正CLDAS
        cldas_obs1 = self.cross_attn1(cldas1, obs1)  # 观测注意力修正CLDAS
        fused1 = self.gate1(cldas_topo1, cldas_obs1)  # 门控融合两种修正

        # 第二层级融合
        cldas_topo2 = self.topo_attn2(cldas2, topo2)
        cldas_obs2 = self.cross_attn2(cldas2, obs2)
        fused2 = self.gate2(cldas_topo2, cldas_obs2)

        # 第三层级融合
        cldas_topo3 = self.topo_attn3(cldas3, topo3)
        cldas_obs3 = self.cross_attn3(cldas3, obs3)
        fused3 = self.gate3(cldas_topo3, cldas_obs3)

        # 第四层级融合
        cldas_topo4 = self.topo_attn4(cldas4, topo4)
        cldas_obs4 = self.cross_attn4(cldas4, obs4)
        fused4 = self.gate4(cldas_topo4, cldas_obs4)

        # 瓶颈层融合
        bottleneck = self.gate4(cldas5, obs5)
        bottleneck = self.gate4(bottleneck, topo5)

        # 解码器路径 - 上采样并融合多尺度特征
        x = self.up1(bottleneck, fused4)
        x = self.up2(x, fused3)
        x = self.up3(x, fused2)
        x = self.up4(x, fused1)

        # 输出层
        logits = self.outc(x)
        return self.softplus(logits)


class ObservationConstrainedLoss(nn.Module):
    """观测约束损失函数 - 确保在观测点处预测准确"""

    def __init__(self, base_loss_fn, alpha=10.0):
        super(ObservationConstrainedLoss, self).__init__()
        self.base_loss_fn = base_loss_fn
        self.alpha = alpha  # 观测点权重因子

    def forward(self, pred, target, obs_mask):
        # 基础损失
        base_loss = self.base_loss_fn(pred, target)

        # 观测点约束损失
        obs_loss = self.base_loss_fn(pred * obs_mask, target * obs_mask)

        # 组合损失
        return base_loss + self.alpha * obs_loss


# 使用示例
def example_usage():
    # 假设已经准备好数据张量
    batch_size, height, width = 4, 256, 256

    # 创建示例数据
    cldas_data = torch.randn(batch_size, 1, height, width)  # CLDAS降水数据
    topo_data = torch.randn(batch_size, 1, height, width)  # 地形数据

    # 创建观测数据 (值和掩膜)
    obs_values = torch.randn(batch_size, 1, height, width)  # 观测值
    obs_mask = torch.bernoulli(torch.full((batch_size, 1, height, width), 0.1))  # 10%的位置有观测
    obs_data = torch.cat([obs_values * obs_mask, obs_mask], dim=1)  # 拼接为2通道

    # 初始化模型
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = MultiSourceUNet().to(device)

    # 前向传播
    cldas_data = cldas_data.to(device)
    topo_data = topo_data.to(device)
    obs_data = obs_data.to(device)

    output = model(cldas_data, topo_data, obs_data)
    print(f"Output shape: {output.shape}")

    # 计算损失
    target = torch.randn(batch_size, 1, height, width).to(device)  # 假设的目标数据
    obs_mask = obs_mask.to(device)

    # 定义损失函数
    base_loss = nn.MSELoss()
    constrained_loss = ObservationConstrainedLoss(base_loss, alpha=10.0)

    loss = constrained_loss(output, target, obs_mask)
    print(f"Loss: {loss.item()}")


if __name__ == "__main__":
    example_usage()