# validate.py
import os
import yaml
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
import rasterio
from rasterio.transform import from_origin

from model.multisource_unet import MultiSourceUNet
from dataset.dataset import MultiSourceDataset


# ====================== 配置 ======================
def load_config(config_path="config/unet_config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


# ====================== 保存预测结果 ======================
def save_as_npy(preds, save_dir, fname):
    os.makedirs(save_dir, exist_ok=True)
    np.save(os.path.join(save_dir, fname + ".npy"), preds)


def save_as_tif(preds, save_dir, fname, transform=None, crs=None):
    """
    preds: numpy array (H, W)
    """
    os.makedirs(save_dir, exist_ok=True)
    h, w = preds.shape
    if transform is None:
        # 默认左上角原点 (0,0)，像素大小 1x1
        transform = from_origin(0, 0, 1, 1)

    with rasterio.open(
        os.path.join(save_dir, fname + ".tif"),
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=1,
        dtype=preds.dtype,
        crs=crs if crs else "+proj=latlong",
        transform=transform,
    ) as dst:
        dst.write(preds, 1)


# ====================== 可视化 ======================
def visualize_comparison(pred, target, save_dir, fname):
    os.makedirs(save_dir, exist_ok=True)
    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.title("Prediction")
    plt.imshow(pred, cmap="Blues")
    plt.colorbar()

    plt.subplot(1, 2, 2)
    plt.title("Target")
    plt.imshow(target, cmap="Greens")
    plt.colorbar()

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, fname + "_compare.png"))
    plt.close()


# ====================== 主函数 ======================
def main():
    # 1. 加载配置
    config = load_config("config/unet_config.yaml")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 2. 加载数据
    val_dataset = MultiSourceDataset(config["data"]["val_dir"], split="val")
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)

    # 3. 加载模型
    model = MultiSourceUNet(n_channels=1, n_classes=config["model"]["num_classes"]).to(device)
    model.load_state_dict(torch.load("checkpoints/best_model.pth", map_location=device))
    model.eval()

    # 4. 输出目录
    save_dir = "outputs/val_predictions"
    os.makedirs(save_dir, exist_ok=True)

    # 5. 推理
    with torch.no_grad():
        for idx, (cldas, topo, obs, target) in enumerate(val_loader):
            cldas, topo, obs = cldas.to(device), topo.to(device), obs.to(device)

            preds = model(cldas, topo, obs)
            preds = preds.squeeze().cpu().numpy()
            target = target.squeeze().cpu().numpy()

            fname = f"sample_{idx}"

            # 保存 npy
            save_as_npy(preds, save_dir, fname)

            # 保存 tif (假设没有地理坐标信息，用默认 transform)
            save_as_tif(preds, save_dir, fname)

            # 保存对比图
            visualize_comparison(preds, target, save_dir, fname)

            print(f"✅ Saved prediction for {fname}")

    print("验证/测试完成！")


if __name__ == "__main__":
    main()
