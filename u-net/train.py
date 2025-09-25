# train.py
import os
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from model.multisource_unet import MultiSourceUNet
from dataset.dataset import MultiSourceDataset
from loss.observation_loss import ObservationConstrainedLoss


# ====================== 配置 ======================
def load_config(config_path="config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


# ====================== 训练函数 ======================
def train_one_epoch(model, dataloader, criterion, optimizer, device, max_grad_norm=1.0):
    model.train()
    total_loss = 0.0

    for cldas, topo, obs, target in tqdm(dataloader, desc="Training"):
        cldas, topo, obs, target = (
            cldas.to(device),
            topo.to(device),
            obs.to(device),
            target.to(device),
        )

        optimizer.zero_grad()
        preds = model(cldas, topo, obs)

        # 构造观测点掩膜 (简单示例: obs>0 的地方为1)
        obs_mask = (obs[:, 0:1, :, :] > 0).float()

        loss = criterion(preds, target, obs_maps=obs[:, 0:1, :, :], mask=obs_mask)
        loss.backward()
        
        # 添加梯度裁剪
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
        
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(dataloader)


def validate_one_epoch(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for cldas, topo, obs, target in tqdm(dataloader, desc="Validation"):
            cldas, topo, obs, target = (
                cldas.to(device),
                topo.to(device),
                obs.to(device),
                target.to(device),
            )

            preds = model(cldas, topo, obs)
            obs_mask = (obs[:, 0:1, :, :] > 0).float()
            loss = criterion(preds, target, obs_maps=obs[:, 0:1, :, :], mask=obs_mask)

            total_loss += loss.item()

    return total_loss / len(dataloader)


# ====================== 主程序 ======================
def main():
    # 1. 加载配置
    config = load_config("config.yaml")

    # 2. 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 3. 数据集
    data_dir = config["data"]["train_dir"]
    val_dir = config["data"]["val_dir"]

    train_dataset = MultiSourceDataset(data_dir, split="train")
    val_dataset = MultiSourceDataset(val_dir, split="val")

    train_loader = DataLoader(train_dataset, batch_size=config["train"]["batch_size"], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config["train"]["batch_size"], shuffle=False)

    # 4. 模型
    model = MultiSourceUNet(n_classes=config["model"]["num_classes"]).to(device)

    # 5. 损失函数 & 优化器
    criterion = ObservationConstrainedLoss(alpha=0.7)
    optimizer = optim.Adam(model.parameters(), lr=config["train"]["lr"])
    
    # 添加学习率调度器
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 
        mode='min',           # 监控验证损失
        factor=0.5,           # 学习率衰减因子
        patience=5,           # 5个epoch无改善则降低学习率
        min_lr=1e-6,          # 最小学习率
        verbose=True          # 打印学习率变化信息
    )

    # 6. 训练循环
    best_val_loss = float("inf")
    save_path = "checkpoints"
    os.makedirs(save_path, exist_ok=True)

    for epoch in range(config["train"]["epochs"]):
        print(f"\nEpoch {epoch+1}/{config['train']['epochs']}")

        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss = validate_one_epoch(model, val_loader, criterion, device)

        # 更新学习率调度器
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]['lr']

        print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | LR: {current_lr:.2e}")

        # 保存最优模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), os.path.join(save_path, "best_model.pth"))
            print(f"✅ 保存最佳模型 (Val Loss: {val_loss:.4f})")

    print("训练完成！")


if __name__ == "__main__":
    main()
