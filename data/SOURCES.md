# 数据来源

## GNSS

`flight.obs`、`code.npz`、`photo.csv` 摘自 Berkay Bahadur、Cemali Altuntas、Yasin Demirel、Taylan Ocalan、Tarik Turk 发布的 [Example Dataset for PPPH-UAV Software](https://doi.org/10.5281/zenodo.18981905)（2026），按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 署名使用。

- `flight.obs` 保留 2022-11-05 GPS 时 09:42:29.991 至 09:44:29.991 的 GPS 和 Galileo 观测，共 601 个 5 Hz 历元。已更新 RINEX 头与卫星数。
- `code.npz` 裁取 CODE 的[精密星历与钟差](https://doi.org/10.7892/boris.75882.3)及[码偏差](https://doi.org/10.7892/boris.75882.2)。时间为 GPS 日内秒，星位为地心地固系坐标（m），钟差和码偏差单位为 s。
- `photo.csv` 按文件名合并曝光时刻与定位结果，保留对应的 68 条 GPS 日内秒、经纬度（°）及椭球高（m）记录。

双点实验使用该航次的实测 GNSS 观测。以 5 Hz Galileo 航迹合成相距 0.50 m 的两个等强静止点回波，三种插值共用 2.5 Hz GPS 定位节点。两峰位置偏差均不超过 0.10 m，且弱峰高出中点至少 3 dB 时，计为分辨成功。

## 实测 SAR（可选）

`uv run main.py --real` 使用另一航次的同步位置与差频信号。如果本地缺少 `data/sar.safetensors`，程序从作者处下载约 711 MB 的压缩包并校验解压。

Henrik Forstén 的[无人机实测数据](https://hforsten.com/sar.safetensors.zip)含 51 200 次扫频、位置与天线姿态。未见原始回波的明确再分发许可。[处理示例](https://github.com/Ttl/torchbp/blob/master/examples/sar_process_safetensor_gpga.py)给出距离与相位约定。

以首次扫频为零时刻，计数间隔 1 ms。位置为局部直角坐标（m），姿态角单位为 rad。用前 48 s 的定位节点插值，取 40–48 s 回波成像。地面中心相对首 4 s 平均水平位置偏移 (970, −636) m，地面高程为 0 m。
