# 珠三角区域多源数据预处理脚本

## 概述

本脚本用于处理珠三角区域的多源气象数据，支持网格格式的降雨数据和NetCDF格式的地形数据。

## 主要功能

- 加载HRCLDAS栅格数据（NetCDF格式）
- 加载网格观测数据（NetCDF格式）
- 加载DEM地形数据（NetCDF格式）
- 空间裁剪、重采样、插值
- 数据对齐、异常值处理、缺失值处理
- 标准化与归一化
- 生成张量格式数据

## 数据格式要求

### 1. HRCLDAS数据
- **格式**: NetCDF (.nc)
- **必需变量**: precipitation
- **坐标变量**: lat, lon, time
- **时间维度**: time

### 2. 网格观测数据
- **格式**: NetCDF (.nc)
- **必需变量**: precipitation
- **坐标变量**: lat, lon, time
- **时间维度**: time

### 3. DEM数据
- **格式**: NetCDF (.nc)
- **变量名**: elevation, height, dem, topography, altitude, z（自动识别）
- **坐标变量**: lat/latitude/y, lon/longitude/x（自动识别）
- **时间维度**: 无

## 配置说明

### 数据路径配置
```python
# HRCLDAS数据目录
HRCLDAS_DIR = r"G:\data\hrcldas"

# 网格观测数据目录
STATION_DIR = r"G:\data\stations"

# DEM数据文件
DEM_FILE = r"G:\data\dem\dem.nc"

# 输出目录
OUTPUT_DIR = r"G:\data\prd_outputs"
```

### 时间范围配置
```python
START_TIME = pd.Timestamp("2022-04-02 00:00")
END_TIME = pd.Timestamp("2022-04-15 00:00")
```

### 空间范围配置
```python
# 珠三角区域边界
PRD_LAT_MIN, PRD_LAT_MAX = 21.5, 24.5
PRD_LON_MIN, PRD_LON_MAX = 112.0, 115.5

# 目标网格大小
GRID_SIZE = (400, 400)
```

## 使用方法

### 1. 准备数据
将数据文件放置在指定目录中：
```
G:\data\
├── hrcldas\          # HRCLDAS数据
│   ├── file1.nc
│   └── file2.nc
├── stations\         # 网格观测数据
│   ├── obs1.nc
│   └── obs2.nc
└── dem\             # DEM数据
    └── dem.nc
```

### 2. 修改配置
编辑 `data.py` 文件中的配置参数，或使用 `config_example.py` 作为模板。

### 3. 运行脚本
```bash
python data.py
```

### 4. 检查结果
处理完成后，检查输出目录中的文件：
- `hrcldas_tensor.npy`: HRCLDAS数据张量
- `obs_tensor.npy`: 观测数据张量
- `dem_tensor.npy`: DEM数据张量
- `normalization_stats.csv`: 标准化统计量
- `data_preprocessing.log`: 处理日志

## 主要修改

相比原始版本，本脚本进行了以下主要修改：

1. **支持网格观测数据**: 新增 `load_grid_observation_data()` 函数
2. **支持NetCDF格式DEM**: 改进 `load_and_preprocess_dem()` 函数
3. **自动坐标识别**: 自动识别不同的坐标变量名称
4. **改进插值算法**: 优化网格数据插值处理
5. **增强错误处理**: 添加更详细的错误信息和日志

## 依赖库

```bash
pip install numpy pandas xarray rasterio scipy geopandas shapely tqdm
```

## 注意事项

1. 确保所有数据文件都包含正确的坐标信息
2. 时间范围配置要与数据文件中的时间维度匹配
3. 空间范围配置要覆盖珠三角区域
4. 处理大量数据时注意内存使用情况

## 故障排除

### 常见问题

1. **找不到坐标变量**: 检查NetCDF文件中的坐标变量名称
2. **时间维度不匹配**: 确认时间范围配置正确
3. **内存不足**: 减少网格大小或分批处理数据
4. **插值失败**: 检查数据质量和坐标范围

### 日志文件
查看 `data_preprocessing.log` 文件获取详细的处理信息和错误信息。