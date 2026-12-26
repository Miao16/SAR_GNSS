# 数据与复现

## 实验环境

Python 3.12，依赖版本见 [requirements.txt](../requirements.txt)。中文图件可用 Noto Sans CJK SC、思源黑体或微软雅黑。以下入口均相对于项目根目录。

| 用途 | 入口 | 结果 |
|:---|:---|:---|
| 依赖 | `python -m pip install -r requirements.txt` | NumPy、SciPy、Matplotlib |
| 完整实验 | `python run.py` | [13 份 CSV](../results/) 和 [23 幅图](../report/figures/)，中间数组在 build/ |
| 仅重绘 | `python figures.py` | 复用上次完整实验的中间数组 |
| 数值测试 | `python -m unittest discover -s tests` | 观测、定位、成像和数据完整性 |
| 原始产品再提取，可选 | `python prepare.py` | 联网传输约 188 MB，覆盖以下五个样本 |

正常实验使用随附的五个文件，无需账户或网络。Linux 下可用 `sha256sum -c data/SHA256SUMS` 对照[发布校验值](SHA256SUMS)。复现实验采用单线程 BLAS 与 OpenMP，环境变量为 `OPENBLAS_NUM_THREADS=1` 和 `OMP_NUM_THREADS=1`。不同数值库、压缩库或字体可能影响末位、存档字节和渲染结果。

## 无人机实测 GNSS

Berkay Bahadur、Cemali Altuntas、Yasin Demirel、Taylan Ocalan、Tarik Turk，2026，[Example Dataset for PPPH-UAV Software](https://doi.org/10.5281/zenodo.18981905)，Zenodo，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。[原始示例包](https://zenodo.org/records/18981905/files/6.Example.zip?download=1)包含观测与配套产品。精密产品来自伯尔尼大学 CODE 的 [IGS MGEX 产品系列](https://igs.org/mgex/data-products/)，SP3 与 CLK 标识为 [10.7892/boris.75882.3](https://doi.org/10.7892/boris.75882.3)，BIA 文件头标识为 [10.7892/boris.75882.2](https://doi.org/10.7892/boris.75882.2)。

| 文件 | 内容与本项目的加工 |
|:---|:---|
| [flight.obs](flight.obs) | FLY_0098.obs 中 2022-11-05 的 GPS / Galileo 连续弧，09:42:29.991 至 09:44:29.991，原观测 GPS 时标。保留 601 历元，更新头和每历元星数，去除其他系统及原注释。伪距为 m，载波为周。 |
| [code.npz](code.npz) | COD0MGXFIN_20223090000 系列。`ids` 为 20 个卫星编号，`orbit_t` 和 `clock_t` 为当日 GPS 秒。`xyz` 为 14×20×3 的地固系卫星坐标，单位 m。`dt` 为 9×20 的卫星钟差，`osb` 为 20×2 的 C1C、C2X 码偏差，单位 s。缺测以 NaN 表示。 |
| [photo.csv](photo.csv) | input_example.csv 与 output.txt 按照片名关联的 68 个曝光记录。第 2234 GPS 周的周内秒减去 518400 得到日内秒，经度和纬度用度，椭球高用 m。该文件是同源处理结果。 |

所选航次没有随附雷达回波。点目标和 21 点船舶为模拟场景，基带复回波按固定随机种子生成。Galileo 与 GPS 共享接收机，同时缺失的运动无法由两条轨迹的差异识别。

## 长江口实测 SAR

© 2021 Capella Space，[Capella Space SAR Open Dataset](https://registry.opendata.aws/capella_opendata/)，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用，见[授权说明](https://support.capellaspace.com/what-is-the-licensing-for-capellas-open-data)。本项目对 CPHD 和 GEO 作局部截取、变换、重采样和成像。原始产品链接为 [CPHD 复相位历史](https://capella-open-data.s3.amazonaws.com/data/2021/4/4/CAPELLA_C03_SM_CPHD_HH_20210404125915_20210404125919/CAPELLA_C03_SM_CPHD_HH_20210404125915_20210404125919.cphd) 与 [GEO 地理编码影像](https://capella-open-data.s3.amazonaws.com/data/2021/4/4/CAPELLA_C03_SM_GEO_HH_20210404125915_20210404125919/CAPELLA_C03_SM_GEO_HH_20210404125915_20210404125919.tif)。[采集记录](https://capella-open-data.s3.us-west-2.amazonaws.com/stac/capella-open-data-by-datetime/capella-open-data-2021/capella-open-data-2021-04/capella-open-data-2021-04-04/CAPELLA_C03_SM_CPHD_HH_20210404125915_20210404125919/CAPELLA_C03_SM_CPHD_HH_20210404125915_20210404125919.json)中的采集编号为 `5cc241c0-127e-437a-8e04-ffd1662a6b83`。

### [estuary.npz](estuary.npz)

CPHD 1.0.1，C03，2021-04-04，条带模式，HH。产品已按场景参考点进行补偿。向量和距离门从 0 开始编号，半开区间省略右端点。原始复谱和逐脉冲参数按同一行截取，绝对时间差异见报告 4.5.1 节。

| 字段 | 定义 |
|:---|:---|
| `rc` | 6144×224 的 complex64 复距离像。向量 [20480, 26624)，每行 6147 个大端有符号 16 位 I/Q 对，乘 AmpSF，沿频率轴作 ifftshift 和 IFFT，保留 [320, 544) 门。 |
| `t`、`valid` | PVP 发射时间，单位 s。有效性来自 SIGNAL 标志，原始行 25271 权重为零。 |
| `tx`、`rx`、`srp` | 每脉冲发射、接收位置和场景参考点，均为 WGS 84 地固坐标，单位 m。 |
| `origin`、`axes` | IARP 地固坐标和以 uIAX、uIAY、叉积为行的正交基。 |
| `fc`、`dr`、`gate` | 中心频率 9649999872 Hz，单程距离间隔 0.749115366 m，首个保留距离门 320。 |

[提取脚本](../prepare.py)限定该产品的 XML 和数据布局。CPHD 文件的头、逐脉冲参数及复谱分别使用字节区间 [0, 11968)、[5254848, 6827712)、[513657536, 664726208)。其中逐脉冲记录按 32 个 8 字节字段解释，TxTime、TxPos、RcvPos、SRPPos、AmpSF、SC0、SCSS、SIGNAL 的起始字偏移分别为 0、1、8、14、17、29、30、31。各片段的 SHA-256 值保存在提取脚本中。

### [geo.npy](geo.npy)

同景 GEO 局部像素值，201×241，行对应沿轨方向，列对应近距方向。原图采用 WGS 84 / UTM 51N、0.8 m 像元，瓦片大小为 512×512。原文件字节 [70314828, 70939523) 为第 21 行、第 10 和 11 列的相邻瓦片，第一块压缩长度为 316664 字节。

局部网格以 m 为单位。设 `h = -(650² + 2840²) / 12742000`，地固坐标为 `origin + [x-650, y+2840, h] @ axes`。将 EPSG:4978 变换至 EPSG:32651 后得到东坐标 E 和北坐标 N。拼接瓦片中的像元中心坐标为

$$
r=(3478372.563324414-N)/0.8-0.5-21\times512
$$

$$
c=(E-367561.4507370769)/0.8-0.5-10\times512 .
$$

提取脚本使用在整个局部网格上对 $x,y,1$ 拟合的仿射系数，双线性重采样到米制网格。该映射只适用于本区域。`geo.npy` 保留配准前的像素，实验时统一施加的平移量见 [registration.csv](../results/registration.csv)。同景 GEO 与重建影像共享原始采集，不能提供独立的绝对位置或船速真值。
