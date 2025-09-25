import yaml

# 定义配置
config = {
    "model": {
        "in_channels": 3,
        "num_classes": 1
    },
    "train": {
        "epochs": 5,
        "batch_size": 1,
        "lr": 0.001
    },
    "data": {
        "train_dir": "data/train",
        "val_dir": "data/val",
        "test_dir": "data/test"
    }
}

# 写入到 yaml 文件
with open("config.yaml", "w", encoding="utf-8") as f:
    yaml.dump(config, f, sort_keys=False)   # sort_keys=False 保持字典顺序
