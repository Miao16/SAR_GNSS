# 数据与复现

在仓库根目录运行 `python prepare.py`。定位和雷达压缩包都支持断点续传。程序核验各包的 SHA-256，成功提取数据后移除临时包。已有完整样本时可离线运行。用 `sha256sum -c data/SHA256SUMS` 核验四个输入文件。实验使用单线程 BLAS 和 OpenMP，环境变量为 `OPENBLAS_NUM_THREADS=1` 和 `OMP_NUM_THREADS=1`。

## 同一航次的无人机位置、姿态和雷达回波

Henrik Forstén 公开了 [无人机系统](https://hforsten.com/homemade-polarimetric-synthetic-aperture-radar-drone.html)、[实测雷达包](https://hforsten.com/sar.safetensors.zip)和 [torchbp 处理示例](https://github.com/Ttl/torchbp/tree/master/examples)。[字段说明](https://github.com/Ttl/torchbp/blob/master/examples/sar_process_safetensor_min_entropy.py)说明位置和天线欧拉角的排列。[差频处理](https://github.com/Ttl/torchbp/blob/master/examples/sar_process_safetensor_gpga.py)给出了距离与相位约定。原始数据未见明确再分发许可，仅提供来源、校验值与获取代码。

压缩包约 711 MB，原文件 `sar.safetensors` 共 2 037 146 088 字节。`prepare.read_radar` 按文件头中的偏移只读映射各字段。

| 字段 | 本实验使用的数据 |
|:---|:---|
| `data` | 51 200 次实测扫频，单通道，每次 19 880 个有符号 16 位差频样本 |
| `counts` | 60 007 至 111 206，连续计数。计数差乘以 0.001 s 得到相对时间 |
| `pos` | 数据集局部三维位置，单位 m |
| `att` | 三个天线欧拉角，单位 rad。第三分量用于相对航向变化 |
| `pri, fsample, fc, bw` | 扫频周期 1 ms，采样率 50 MHz，中心频率约 5.801 GHz，有效带宽 497 MHz |

每条扫频有对应位置和姿态，无法据此推断原始 GNSS 采样率。文件中没有接收机原始观测、原始惯性测量或独立定位真值。以首 4 000 次扫频的平均水平位置为原点，地面中心的局部偏移为 (970, −636, 0) m。横轴沿此偏移的水平方向，纵轴逆时针转 90°，地面高程为 0 m。沿用样例的 0.5 m 系统距离延迟。

### 实验条件

- 对前 48 s 取 12 个不重叠的 4 s 孔径。保留第 48 s 位置用于最后一个插值端点。完整航迹、匀速直线、抽稀位置与两种假设杆臂使用相同回波和地面网格。±0.30 m 杆臂是人为设定的敏感性检验。
- 前 16 s 用于标定。后续孔径中心从 18 s 至 46 s，间隔 4 s。只将缺口两端之间的位置设为缺测，同步姿态仍可用。例如 1 s 缺口遮蔽 999 个位置。完整位置及其图像作为恢复程度的参考，这项实验不能替代真实 GNSS 失锁试验。
- `gaps.csv` 中 `position_mm` 与 `range_mm` 分别是缺口内三维位置和中心斜距的均方根误差。`edge_mps` 取两个接缝前后各 5 ms 平均速度差的较大值，单位 m/s。`image_pct` 为幅度图差的二范数除以完整幅度图的二范数，再乘 100。`correlation` 为归一化复内积的模。`peak_db` 以完整图像峰值为基准。
- `gap_channels.csv` 中 `spline` 和 `assisted` 两项分别用三次样条、姿态辅助航迹成像。`gate` 和 `phase` 分别只将样条给出的取样距离、校正相位替换为姿态辅助值。`radar_windows.csv` 中对应的基准和替换项是直线与逐扫频位置。

## 无人机实测 GNSS

Berkay Bahadur、Cemali Altuntas、Yasin Demirel、Taylan Ocalan、Tarik Turk，2026，[Example Dataset for PPPH-UAV Software](https://doi.org/10.5281/zenodo.18981905)，Zenodo，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。[原始示例包](https://zenodo.org/records/18981905/files/6.Example.zip?download=1)包含观测与配套产品。精密产品来自伯尔尼大学 CODE 的 [IGS MGEX 产品系列](https://igs.org/mgex/data-products/)，SP3 与 CLK 标识为 [10.7892/boris.75882.3](https://doi.org/10.7892/boris.75882.3)，BIA 文件头标识为 [10.7892/boris.75882.2](https://doi.org/10.7892/boris.75882.2)。

| 文件 | 内容与本项目的加工 |
|:---|:---|
| `flight.obs` | FLY_0098.obs 中 2022-11-05 的 GPS / Galileo 连续弧，09:42:29.991 至 09:44:29.991，原观测 GPS 时标。保留 601 历元，更新头和每历元星数，去除其他系统及原注释。伪距为 m，载波为周。 |
| `code.npz` | COD0MGXFIN_20223090000 系列。`ids` 为 20 个卫星编号，`orbit_t` 和 `clock_t` 为当日 GPS 秒。`xyz` 为 14×20×3 的地固系卫星坐标，单位 m。`dt` 为 9×20 的卫星钟差，`osb` 为 20×2 的 C1C、C2X 码偏差，单位 s。缺测以 NaN 表示。 |
| `photo.csv` | input_example.csv 与 output.txt 按照片名关联的 68 个曝光记录。第 2234 GPS 周的周内秒减去 518400 得到日内秒，经度和纬度用度，椭球高用 m。该文件是同源处理结果。 |

该航次与雷达实验相互独立，没有随附雷达回波。点目标为模拟场景，基带复回波按固定随机种子生成。Galileo 与 GPS 共享接收机，同时缺失的运动无法由两条轨迹的差异识别。

双点沿航向位于 −0.25 m 和 0.25 m。`results/pairs.csv` 记录最强两峰中较大的位置偏差，以及弱峰相对于几何中点的幅度差。两峰偏差均不超过 0.10 m 且幅度差达到 3 dB 时，`resolved` 为 1。
