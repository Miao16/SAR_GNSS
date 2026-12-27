# 数据与复现

在项目根目录执行 `python prepare.py`，脚本核验原始文件的 SHA-256 后在本目录生成四个文件。同名样本会被覆盖。Linux 下用 `sha256sum -c data/SHA256SUMS` 对照[本次生成的校验值](SHA256SUMS)。复现环境采用单线程 BLAS 与 OpenMP，环境变量为 `OPENBLAS_NUM_THREADS=1` 和 `OMP_NUM_THREADS=1`。不同数值库、压缩库和字体版本可能影响末位、存档字节或图形渲染。

## 无人机实测 GNSS

Berkay Bahadur、Cemali Altuntas、Yasin Demirel、Taylan Ocalan、Tarik Turk，2026，[Example Dataset for PPPH-UAV Software](https://doi.org/10.5281/zenodo.18981905)，Zenodo，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。[原始示例包](https://zenodo.org/records/18981905/files/6.Example.zip?download=1)包含观测与配套产品。精密产品来自伯尔尼大学 CODE 的 [IGS MGEX 产品系列](https://igs.org/mgex/data-products/)，SP3 与 CLK 标识为 [10.7892/boris.75882.3](https://doi.org/10.7892/boris.75882.3)，BIA 文件头标识为 [10.7892/boris.75882.2](https://doi.org/10.7892/boris.75882.2)。

| 文件 | 内容与本项目的加工 |
|:---|:---|
| `flight.obs` | FLY_0098.obs 中 2022-11-05 的 GPS / Galileo 连续弧，09:42:29.991 至 09:44:29.991，原观测 GPS 时标。保留 601 历元，更新头和每历元星数，去除其他系统及原注释。伪距为 m，载波为周。 |
| `code.npz` | COD0MGXFIN_20223090000 系列。`ids` 为 20 个卫星编号，`orbit_t` 和 `clock_t` 为当日 GPS 秒。`xyz` 为 14×20×3 的地固系卫星坐标，单位 m。`dt` 为 9×20 的卫星钟差，`osb` 为 20×2 的 C1C、C2X 码偏差，单位 s。缺测以 NaN 表示。 |
| `photo.csv` | input_example.csv 与 output.txt 按照片名关联的 68 个曝光记录。第 2234 GPS 周的周内秒减去 518400 得到日内秒，经度和纬度用度，椭球高用 m。该文件是同源处理结果。 |

所选航次没有随附雷达回波。点目标和 21 点船舶为模拟场景，基带复回波按固定随机种子生成。Galileo 与 GPS 共享接收机，同时缺失的运动无法由两条轨迹的差异识别。

双点沿航向位于 −0.25 m 和 0.25 m。`results/pairs.csv` 记录最强两峰中较大的位置偏差，以及弱峰相对于几何中点的幅度差。两峰偏差均不超过 0.10 m 且幅度差达到 3 dB 时，`resolved` 为 1。

## 无人机实测雷达与位置

Henrik Forstén 的 [torchbp 样例说明](https://github.com/Ttl/torchbp/tree/master/examples)、[雷达数据](https://hforsten.com/sar.safetensors.zip)、[处理示例](https://github.com/Ttl/torchbp/blob/master/examples/sar_process_safetensor_gpga.py)与[无人机系统介绍](https://hforsten.com/homemade-polarimetric-synthetic-aperture-radar-drone.html)。原始雷达包未见明确的再分发许可，仅提供来源和提取方法。该航次与前述 GNSS 实验不同。

[提取脚本](../prepare.py)以 HTTP 字节区间请求获取压缩包的前 54 MiB。按本版本的文件布局提取以下字段，保存为 `sweeps.npz`。

| 字段 | 含义 |
|:---|:---|
| `beat` | 第一个通道的 4000 条实测差频记录，每条含 19880 个有符号 16 位采样值。 |
| `counts`、`pos` | 计数 60007 至 64007 及对应局部三维位置，单位 m。最后一个位置仅作为插值边界。以首条为零时刻，相对时间为计数差乘以扫频周期。 |
| `pri`、`fs`、`fc`、`bw` | 扫频周期 0.001 s，采样率 50 MHz，中心频率约 5.801 GHz，带宽 497 MHz。 |

同步位置的间隔为 1 ms，无法据此推断 GNSS 的原生观测率，也没有独立位置真值。以 4000 次观测的平均平面位置为原点，选取原坐标方向上偏移 (970, −636, 0) m 的场景中心，保持原高程基准。局部横轴为地面径向，纵轴与其正交，成像平面高程为 0 m。等效系统距离延迟沿用作者的 0.5 m。全幅与分区结果共用一组回波、窗函数和网格。
