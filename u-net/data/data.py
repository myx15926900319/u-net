"""
珠三角区域多源数据预处理脚本（NetCDF专用版）
- 直接加载格网化的 HRCLDAS、站点观测和 DEM 数据（全部NetCDF格式）
- 坐标对齐、空间裁剪、标准化处理
- 生成张量格式数据

数据格式要求：
- HRCLDAS数据：NetCDF格式，包含precipitation变量
- 站点观测数据：NetCDF格式，包含precipitation变量  
- DEM数据：NetCDF格式，包含elevation/height/dem等变量
"""

import os
import numpy as np
import pandas as pd
import xarray as xr
import logging

# ====================== 配置参数 ======================

# 数据目录
HRCLDAS_DIR = r"G:\data\hrcldas"
STATION_DIR = r"G:\data\stations"
DEM_FILE = r"G:\data\dem\dem.nc"

# 输出目录
OUTPUT_DIR = r"G:\data\prd_outputs"

# 时间范围
START_TIME = pd.Timestamp("2022-04-02 00:00")
END_TIME = pd.Timestamp("2022-04-15 00:00")

# 珠三角区域边界
PRD_LAT_MIN, PRD_LAT_MAX = 21.5, 24.5
PRD_LON_MIN, PRD_LON_MAX = 112.0, 115.5

# 变量设置
HRCLDAS_VARS = ["precipitation"]
OBS_VARS = ["precipitation"]
NORMALIZE = True

# 数据处理参数
MAX_PRECIPITATION = 500.0
MIN_PRECIPITATION = 0.0

# ====================== 日志配置 ======================

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(OUTPUT_DIR, "data_preprocessing.log")),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ====================== 工具函数 ======================

def list_files(in_dir, ext):
    """列出指定目录下的指定扩展名文件"""
    files = [os.path.join(in_dir, f) for f in os.listdir(in_dir) if f.endswith(ext)]
    files.sort()
    return files

def handle_missing_values(data, fill_value=0.0):
    """处理缺失值"""
    if isinstance(data, np.ndarray):
        return np.where(np.isnan(data), fill_value, data)
    elif hasattr(data, 'fillna'):
        return data.fillna(fill_value)
    return data

def detect_and_handle_outliers(data, min_val, max_val):
    """检测和处理异常值"""
    if isinstance(data, np.ndarray):
        return np.clip(data, min_val, max_val)
    elif hasattr(data, 'where'):
        return data.where((data >= min_val) & (data <= max_val),
                          other=np.clip(data, min_val, max_val))
    return data

def normalize_data(arr):
    """标准化数据"""
    mean = np.nanmean(arr)
    std = np.nanstd(arr)
    return (arr - mean) / (std + 1e-8), {"mean": mean, "std": std}

def load_hrcldas_data(data_dir, start_time, end_time):
    """加载HRCLDAS格网数据"""
    logger.info(f"加载HRCLDAS数据: {data_dir}")
    paths = list_files(data_dir, ".nc")
    datasets = []
    
    for p in paths:
        try:
            ds = xr.open_dataset(p)
            if "time" in ds.dims:
                ds = ds.sel(time=slice(start_time, end_time))
            datasets.append(ds)
        except Exception as e:
            logger.error(f"加载HRCLDAS文件 {p} 失败: {e}")
    
    if not datasets:
        raise RuntimeError("未能加载任何HRCLDAS数据")
    
    # 合并数据集
    combined = xr.concat(datasets, dim="time") if len(datasets) > 1 else datasets[0]
    
    # 裁剪到珠三角区域
    combined = combined.sel(
        lat=slice(PRD_LAT_MIN, PRD_LAT_MAX),
        lon=slice(PRD_LON_MIN, PRD_LON_MAX)
    )
    
    # 处理变量
    kept = {}
    for v in HRCLDAS_VARS:
        if v in combined:
            data = combined[v]
            data = handle_missing_values(data)
            data = detect_and_handle_outliers(data, MIN_PRECIPITATION, MAX_PRECIPITATION)
            kept[v] = data
        else:
            logger.warning(f"HRCLDAS 不包含变量 {v}")
    
    logger.info(f"HRCLDAS数据维度: {list(kept.values())[0].shape if kept else '无数据'}")
    return kept

def load_station_grid_data(data_dir, start_time, end_time):
    """加载站点格网观测数据"""
    logger.info(f"加载站点格网数据: {data_dir}")
    paths = list_files(data_dir, ".nc")  # 假设站点数据也是nc格式
    datasets = []
    
    for p in paths:
        try:
            ds = xr.open_dataset(p)
            if "time" in ds.dims:
                ds = ds.sel(time=slice(start_time, end_time))
            datasets.append(ds)
        except Exception as e:
            logger.error(f"加载站点格网文件 {p} 失败: {e}")
    
    if not datasets:
        raise RuntimeError("未能加载任何站点格网数据")
    
    # 合并数据集
    combined = xr.concat(datasets, dim="time") if len(datasets) > 1 else datasets[0]
    
    # 裁剪到珠三角区域
    combined = combined.sel(
        lat=slice(PRD_LAT_MIN, PRD_LAT_MAX),
        lon=slice(PRD_LON_MIN, PRD_LON_MAX)
    )
    
    # 处理变量
    kept = {}
    for v in OBS_VARS:
        if v in combined:
            data = combined[v]
            data = handle_missing_values(data)
            data = detect_and_handle_outliers(data, MIN_PRECIPITATION, MAX_PRECIPITATION)
            kept[v] = data
        else:
            logger.warning(f"站点格网数据不包含变量 {v}")
    
    logger.info(f"站点格网数据维度: {list(kept.values())[0].shape if kept else '无数据'}")
    return kept

def load_dem_data(dem_path):
    """加载NetCDF格式的DEM数据"""
    logger.info(f"加载DEM数据: {dem_path}")
    
    ds = xr.open_dataset(dem_path)
    
    # 自动识别DEM变量
    dem_var = None
    possible_vars = ['elevation', 'height', 'dem', 'topography', 'altitude', 'z']
    for var in possible_vars:
        if var in ds.variables:
            dem_var = var
            break
    
    if dem_var is None:
        dem_var = list(ds.data_vars)[0]
    
    logger.info(f"使用DEM变量: {dem_var}")
    
    # 裁剪到珠三角区域
    dem_data = ds[dem_var].sel(
        lat=slice(PRD_LAT_MIN, PRD_LAT_MAX),
        lon=slice(PRD_LON_MIN, PRD_LON_MAX)
    )
    
    # 处理缺失值
    dem_data = handle_missing_values(dem_data, fill_value=0.0)
    
    logger.info(f"DEM数据维度: {dem_data.shape}")
    return dem_data

def align_grids(hrcldas_data, station_data, dem_data):
    """对齐不同数据的网格坐标"""
    logger.info("开始网格坐标对齐")
    
    # 以HRCLDAS数据为基准
    base_lat = hrcldas_data[HRCLDAS_VARS[0]].lat.values
    base_lon = hrcldas_data[HRCLDAS_VARS[0]].lon.values
    
    aligned_data = {}
    
    # 对齐HRCLDAS数据（已经是基准）
    for var_name, data in hrcldas_data.items():
        aligned_data[f"hrcldas_{var_name}"] = data
    
    # 对齐站点数据
    for var_name, data in station_data.items():
        try:
            aligned_station = data.interp(
                lat=base_lat, 
                lon=base_lon, 
                method='nearest',
                assume_sorted=True
            )
            aligned_data[f"station_{var_name}"] = aligned_station
        except Exception as e:
            logger.warning(f"站点数据 {var_name} 对齐失败: {e}")
            aligned_data[f"station_{var_name}"] = data
    
    # 对齐DEM数据（NetCDF格式，直接使用interp）
    try:
        aligned_dem = dem_data.interp(
            lat=base_lat, 
            lon=base_lon, 
            method='nearest',
            assume_sorted=True
        )
        aligned_data["dem"] = aligned_dem
    except Exception as e:
        logger.warning(f"DEM数据对齐失败: {e}")
        aligned_data["dem"] = dem_data
    
    logger.info("网格坐标对齐完成")
    return aligned_data, base_lat, base_lon

def create_tensor_data(aligned_data, base_lat, base_lon):
    """创建张量格式数据"""
    logger.info("创建张量格式数据")
    
    time_dim = len(aligned_data[f"hrcldas_{HRCLDAS_VARS[0]}"].time)
    lat_dim = len(base_lat)
    lon_dim = len(base_lon)
    
    # 初始化张量
    hrcldas_tensor = np.zeros((time_dim, lat_dim, lon_dim), dtype=np.float32)
    obs_tensor = np.zeros((time_dim, lat_dim, lon_dim), dtype=np.float32)
    dem_tensor = np.zeros((lat_dim, lon_dim), dtype=np.float32)
    normalization_stats = {}
    
    # 处理HRCLDAS数据
    for var in HRCLDAS_VARS:
        key = f"hrcldas_{var}"
        if key in aligned_data:
            data = aligned_data[key].values
            if NORMALIZE:
                normalized_data, stats = normalize_data(data)
                hrcldas_tensor = normalized_data
                normalization_stats[key] = stats
            else:
                hrcldas_tensor = data.astype(np.float32)
    
    # 处理站点观测数据
    for var in OBS_VARS:
        key = f"station_{var}"
        if key in aligned_data:
            data = aligned_data[key].values
            if NORMALIZE:
                normalized_data, stats = normalize_data(data)
                obs_tensor = normalized_data
                normalization_stats[key] = stats
            else:
                obs_tensor = data.astype(np.float32)
    
    # 处理DEM数据
    if "dem" in aligned_data:
        dem_data = aligned_data["dem"]
        dem_values = dem_data.values if hasattr(dem_data, 'values') else dem_data
        
        if dem_values.ndim == 2:
            dem_tensor = dem_values.astype(np.float32)
        elif dem_values.ndim == 3:
            dem_tensor = dem_values[0].astype(np.float32)
        
        if NORMALIZE:
            normalized_dem, stats = normalize_data(dem_tensor)
            dem_tensor = normalized_dem
            normalization_stats["dem"] = stats
    
    logger.info(f"张量数据形状 - HRCLDAS: {hrcldas_tensor.shape}, 观测: {obs_tensor.shape}, DEM: {dem_tensor.shape}")
    return hrcldas_tensor, obs_tensor, dem_tensor, normalization_stats

def save_tensor_data(hrcldas_tensor, obs_tensor, dem_tensor, stats, output_dir):
    """保存张量数据和统计量"""
    logger.info("保存张量数据")
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存张量数据
    np.save(os.path.join(output_dir, "hrcldas_tensor.npy"), hrcldas_tensor)
    np.save(os.path.join(output_dir, "obs_tensor.npy"), obs_tensor)
    np.save(os.path.join(output_dir, "dem_tensor.npy"), dem_tensor)
    
    # 保存统计信息
    stats_df = pd.DataFrame.from_dict(stats, orient='index')
    stats_df.to_csv(os.path.join(output_dir, "normalization_stats.csv"))
    
    # 保存坐标信息
    coords_info = {
        'time_steps': hrcldas_tensor.shape[0],
        'lat_points': hrcldas_tensor.shape[1],
        'lon_points': hrcldas_tensor.shape[2],
        'prd_region': [PRD_LAT_MIN, PRD_LAT_MAX, PRD_LON_MIN, PRD_LON_MAX]
    }
    pd.DataFrame.from_dict(coords_info, orient='index').to_csv(
        os.path.join(output_dir, "coordinates_info.csv")
    )
    
    logger.info(f"数据已保存到: {output_dir}")

def main():
    """主处理函数"""
    try:
        # 加载数据
        hrcldas_data = load_hrcldas_data(HRCLDAS_DIR, START_TIME, END_TIME)
        station_data = load_station_grid_data(STATION_DIR, START_TIME, END_TIME)
        dem_data = load_dem_data(DEM_FILE)
        
        # 对齐网格
        aligned_data, base_lat, base_lon = align_grids(hrcldas_data, station_data, dem_data)
        
        # 创建张量数据
        hrcldas_tensor, obs_tensor, dem_tensor, stats = create_tensor_data(
            aligned_data, base_lat, base_lon
        )
        
        # 保存结果
        save_tensor_data(hrcldas_tensor, obs_tensor, dem_tensor, stats, OUTPUT_DIR)
        
        logger.info("数据处理完成")
        return hrcldas_tensor, obs_tensor, dem_tensor, stats

    except Exception as e:
        logger.error(f"处理过程中发生错误: {e}")
        raise

if __name__ == "__main__":
    hrcldas_tensor, obs_tensor, dem_tensor, stats = main()