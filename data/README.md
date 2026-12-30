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
| `att` | 三个天线欧拉角，单位 rad。本次插值与校相不使用姿态角 |
| `pri, fsample, fc, bw` | 扫频周期 1 ms，采样率 50 MHz，中心频率约 5.801 GHz，有效带宽 497 MHz |

每条扫频有对应位置和姿态，无法据此推断原始 GNSS 采样率。文件中没有接收机原始观测、原始惯性测量或独立定位真值。以首 4 000 次扫频的平均水平位置为原点，地面中心的局部偏移为 (970, −636, 0) m。横轴沿此偏移的水平方向，纵轴逆时针转 90°，地面高程为 0 m。沿用样例的 0.5 m 系统距离延迟。

### 航迹、成像和检验区

选用前 48 s，分成六个不重叠的 8 s 孔径，保留第 48 s 的位置作末端约束。每 0.4 s 取一个位置，直线和非扭结三次样条共用 121 个节点。用同一组 48 000 次实测扫频比较两种插值与逐扫频记录。距离向加汉明窗并四倍补零，方位向加汉宁窗。地面径向、切向各取 480 个像素，间隔 0.2 m，中心在 −47.9 至 47.9 m。

沿地面径向每 16 m 为一组，组内 1 至 7 m 用于估计公共相位，9 至 15 m 用于检验，均左闭右开。每 100 次扫频合成一幅子孔径图像，在 21 600 个估计像素上优化熵与 0.002 倍相位均方值之和。余弦基扣除常量和线性项。比较直接求至 32 阶与依次求至 8、16、32 阶两种方式。最终在原始扫频时刻重新成像。两区拥有不同像素，共用雷达回波。

| 文件 | 记录内容 |
|:---|:---|
| `range.csv` | 各孔径中心斜距相对逐扫频位置的差值均方根，单位 mm。保留常量与线性项 |
| `phase.csv` | 按扫频记录直接求解与分级求解的相位改正量，单位 rad。每个孔径分别估计 |
| `quality.csv` | 估计区和检验区的自然对数熵、强度标准差与均值之比、最亮 1% 像素的能量占比、相对数字幅度峰值。峰值未作辐射定标 |
| `widths.csv` | 用样条图像中检验区总能量最大的列固定剖面。记录列坐标、切向峰位和容纳全列一半能量的最短连续像素区间宽度，单位 m |

`linear`、`spline`、`record` 分别为直线、样条和逐扫频记录。`single` 和 `focused` 分别为样条上直接、分级求解的自聚焦结果。实测数据没有已知地面控制点，能量集中程度不能直接换算为定位精度或点目标分辨率。

## 无人机实测 GNSS

Berkay Bahadur、Cemali Altuntas、Yasin Demirel、Taylan Ocalan、Tarik Turk，2026，[Example Dataset for PPPH-UAV Software](https://doi.org/10.5281/zenodo.18981905)，Zenodo，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。[原始示例包](https://zenodo.org/records/18981905/files/6.Example.zip?download=1)包含观测与配套产品。精密产品来自伯尔尼大学 CODE 的 [IGS MGEX 产品系列](https://igs.org/mgex/data-products/)，SP3 与 CLK 标识为 [10.7892/boris.75882.3](https://doi.org/10.7892/boris.75882.3)，BIA 文件头标识为 [10.7892/boris.75882.2](https://doi.org/10.7892/boris.75882.2)。

| 文件 | 内容与本项目的加工 |
|:---|:---|
| `flight.obs` | FLY_0098.obs 中 2022-11-05 的 GPS / Galileo 连续弧，09:42:29.991 至 09:44:29.991，原观测 GPS 时标。保留 601 历元，更新头和每历元星数，去除其他系统及原注释。伪距为 m，载波为周，多普勒为 Hz。 |
| `code.npz` | COD0MGXFIN_20223090000 系列。`ids` 为 20 个卫星编号，`orbit_t` 和 `clock_t` 为当日 GPS 秒。`xyz` 为 14×20×3 的地固系卫星坐标，单位 m。`dt` 为 9×20 的卫星钟差，`osb` 为 20×2 的 C1C、C2X 码偏差，单位 s。缺测以 NaN 表示。 |
| `photo.csv` | input_example.csv 与 output.txt 按照片名关联的 68 个曝光记录。第 2234 GPS 周的周内秒减去 518400 得到日内秒，经度和纬度用度，椭球高用 m。该文件是同源处理结果。 |

### 位置节点和双点仿真

该航次与雷达航次相互独立。GPS 观测在定位前按 1、2.5、5 Hz 等间隔取样。以 C1C、C2X 双频伪距确定平均位置，以 L1C 估计相邻历元位置差，D1C 提供节点速度。Galileo 以 L1X 单独估计位移，初始坐标用前两次曝光位置外推，D1X 用于构造备选参考曲线。两星座共用接收机，不能据此测定绝对定位误差。

以航段水平运动方向为沿航向，横航向向左，高程向上。各 4 s 孔径独立平移到平均位置 (0, −480, 150) m。采用 5 Hz Galileo 样条参考航迹生成两个等强静止点的复回波，另以 Galileo 直线和速度约束插值检验参考曲线影响。载频 5.4 GHz，带宽 180 MHz，脉冲重复频率 256 Hz，复高斯噪声均方根幅度 0.05。种子为孔径中心相对秒数。每组内所有算法共用相同回波、网格和权重。

| 文件 | 记录内容 |
|:---|:---|
| `positions.csv` | 2.5 Hz GPS 地心地固系坐标及速度，分别为 m 和 m/s。时间为改正接收机钟差后的 GPS 日内秒 |
| `midpoint.csv` | 300 个实测中间历元相对于各自两端连线的视线位移，单位 mm。时间从首历元起算 |
| `targets.csv` | 按参考航迹、GPS 频率、插值方法、孔径中心时刻统计去除常量与一次项的斜距残差、相干因子、峰位偏差、中点幅度差、分辨标志和相对参考图像的峰值变化 |
| `crossed.csv` | 固定 2.5 Hz，交叉替换反投影中的取样航迹 `gate` 和校相航迹 `phase`，与 `targets.csv` 同一批孔径对应 |

双点沿航向位于 −0.25 m 和 0.25 m。两处最强局部峰按坐标排序，最大位置偏差不超过 0.10 m，且弱峰高出几何中点至少 3 dB 时，`resolved` 为 1。`velocity` 表示用多普勒速度给出端点斜率的三次 Hermite 插值。成像前的偏离量估计使用 `positions.csv`，将区间两端的速度差沿场景中心视线投影，乘时间间隔的八分之一，再对每个孔径内的十段取均方根。
