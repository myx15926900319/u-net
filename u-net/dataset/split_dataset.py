# split_dataset.py
import os
import pandas as pd

def split_dataset(metadata_csv, save_dir):
    """
    Args:
        metadata_csv: str, 包含所有样本的 metadata.csv
                      必须有一列 'time' (格式: YYYY-MM-DD HH:MM)
        save_dir: str, 输出目录
    """
    os.makedirs(save_dir, exist_ok=True)

    # 读取 metadata
    df = pd.read_csv(metadata_csv)
    if "time" not in df.columns:
        raise ValueError("metadata.csv 必须包含 'time' 列！")

    df["time"] = pd.to_datetime(df["time"])

    # 定义时间范围
    train_start, train_end = "2022-04-02 00:00", "2022-04-09 00:00"
    val_start,   val_end   = "2022-04-10 00:00", "2022-04-12 00:00"
    test_start,  test_end  = "2022-04-13 00:00", "2022-04-15 00:00"

    # 筛选子集
    train_df = df[(df["time"] >= train_start) & (df["time"] <= train_end)].copy()
    val_df   = df[(df["time"] >= val_start)   & (df["time"] <= val_end)].copy()
    test_df  = df[(df["time"] >= test_start)  & (df["time"] <= test_end)].copy()

    # 保存结果
    train_df.to_csv(os.path.join(save_dir, "train.csv"), index=False)
    val_df.to_csv(os.path.join(save_dir, "val.csv"), index=False)
    test_df.to_csv(os.path.join(save_dir, "test.csv"), index=False)

    print(f"✅ 数据集划分完成：")
    print(f"  Train: {len(train_df)} samples ({train_start} ~ {train_end})")
    print(f"  Val:   {len(val_df)} samples ({val_start} ~ {val_end})")
    print(f"  Test:  {len(test_df)} samples ({test_start} ~ {test_end})")


if __name__ == "__main__":
    # 示例：假设 metadata.csv 在 data/ 目录下
    split_dataset("data/metadata.csv", save_dir="data/splits")
