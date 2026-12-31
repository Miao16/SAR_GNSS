# 数据来源

## GNSS

`flight.obs`、`code.npz`、`photo.csv` 摘自 Berkay Bahadur、Cemali Altuntas、Yasin Demirel、Taylan Ocalan、Tarik Turk 发布的 [Example Dataset for PPPH-UAV Software](https://doi.org/10.5281/zenodo.18981905)（2026），按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 署名使用。

- `flight.obs` 保留 2022-11-05 GPS 时 09:42:29.991 至 09:44:29.991 的 GPS 和 Galileo 观测，共 601 个 5 Hz 历元。已更新 RINEX 头与卫星数。
- `code.npz` 裁取 CODE 的[精密星历与钟差](https://doi.org/10.7892/boris.75882.3)及[码偏差](https://doi.org/10.7892/boris.75882.2)。时间为 GPS 日内秒，星位为地心地固系坐标（m），钟差和码偏差单位为 s。
- `photo.csv` 按文件名合并曝光时刻与定位结果，保留对应的 68 条 GPS 日内秒、经纬度（°）及椭球高（m）记录。

双点实验使用该航次的实测航迹，回波为仿真。两个等强静止点沿航向相距 0.50 m。

## SAR

`sar.safetensors` 为 Henrik Forstén 提供的[无人机实测数据](https://hforsten.com/sar.safetensors.zip)，含同步位置、天线姿态和 51 200 次扫频的差频信号，来自另一次飞行。未见原始回波的明确再分发许可，公开仓库从作者处下载。[处理示例](https://github.com/Ttl/torchbp/blob/master/examples/sar_process_safetensor_gpga.py)给出距离与相位约定。

以首次扫频为零时刻，计数间隔 1 ms。位置为局部直角坐标（m），姿态角单位为 rad。取前 48 s 成像，地面中心相对首 4 s 平均水平位置偏移 (970, −636) m，地面高程为 0 m。
