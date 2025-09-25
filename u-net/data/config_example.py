"""
数据预处理配置示例
适用于网格格式的降雨数据和NetCDF格式的地形数据
"""

# ====================== 数据路径配置 ======================

# HRCLDAS数据目录（NetCDF格式）
HRCLDAS_DIR = r"G:\data\hrcldas"

# 网格观测数据目录（NetCDF格式）
STATION_DIR = r"G:\data\stations"

# DEM数据文件（NetCDF格式）
DEM_FILE = r"G:\data\dem\dem.nc"

# 输出目录
OUTPUT_DIR = r"G:\data\prd_outputs"

# ====================== 时间范围配置 ======================

# 处理的时间范围
START_TIME = "2022-04-02 00:00"
END_TIME = "2022-04-15 00:00"

# ====================== 空间范围配置 ======================

# 珠三角区域边界
PRD_LAT_MIN, PRD_LAT_MAX = 21.5, 24.5
PRD_LON_MIN, PRD_LON_MAX = 112.0, 115.5

# 目标网格大小
GRID_SIZE = (400, 400)

# ====================== 变量配置 ======================

# HRCLDAS变量名
HRCLDAS_VARS = ["precipitation"]

# 观测变量名
OBS_VARS = ["precipitation"]

# 是否进行标准化
NORMALIZE = True

# ====================== 数据处理参数 ======================

# 降水数据范围限制
MAX_PRECIPITATION = 500.0
MIN_PRECIPITATION = 0.0

# ====================== 数据格式说明 ======================

"""
数据格式要求：

1. HRCLDAS数据（NetCDF格式）：
   - 文件扩展名：.nc
   - 必须包含变量：precipitation
   - 坐标变量：lat, lon, time
   - 时间维度：time

2. 网格观测数据（NetCDF格式）：
   - 文件扩展名：.nc
   - 必须包含变量：precipitation
   - 坐标变量：lat, lon, time
   - 时间维度：time

3. DEM数据（NetCDF格式）：
   - 文件扩展名：.nc
   - 变量名：elevation, height, dem, topography, altitude, z（自动识别）
   - 坐标变量：lat/latitude/y, lon/longitude/x（自动识别）
   - 无时间维度

使用步骤：
1. 将数据文件放置在指定目录
2. 修改上述配置参数
3. 运行 data.py 脚本
4. 检查输出目录中的结果文件
"""