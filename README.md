# 无人机 SAR 的 GNSS 航迹插值与自聚焦

相同的定位节点，怎样估计两次定位之间的天线运动？用实测无人机 GNSS 观测驱动双点仿真，再用另一航次同步采集的位置与实测雷达回波检验聚焦。全程等间隔取定位节点，保留所选孔径内全部雷达观测。

## 运行

采用 Python 3.12。绘图需要宋体（SimSun）和 Times New Roman。首次准备数据需联网，建议预留 4 GB 空间。[数据说明](data/README.md)列出来源、许可、时间和坐标约定。

```bash
python -m pip install -r requirements.txt
python prepare.py
sha256sum -c data/SHA256SUMS
python -m unittest discover -s tests
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python run.py
```

CPU 完整成像需要数十分钟。数值表写入 `results/`，复图像和剖面写入 `build/`。PNG 和 PDF 图件分别在 `report/figures/`、`build/vector/`。保留这些中间数组与原始数据后，运行 `python figures.py` 可单独重绘。

## 实验

- `gnss.py` 以双频伪距确定平均位置，用历元间载波相位差分估计短时位移，用多普勒观测估计速度。按 1、2.5、5 Hz 分别解算。
- `experiment.py` 比较直线、三次样条和多普勒速度约束的 Hermite 插值。`sar.py` 对相距 0.50 m 的两个等强散射点成像，允许分别指定取样和校相使用的航迹。
- `autofocus.py` 在实测图像的部分地面条带上估计余弦相位系数，逐扫频重新成像，再在其他条带上评价能量分布。
- `run.py` 使用固定输入与随机种子生成对照结果。主仿真中只改变取样航迹时，分辨结果保持 10/30。只改变相位校正时，结果升至 29/30。实测回波没有配套的原始多普勒观测，单独评价插值与残余相位校正。

早期运动目标仿真可用 `python run.py --ship` 单独运行。早期缺测实验的工具保留在 `gap.py` 中，默认实验不调用。公开仓库只维护源代码、测试与复现说明。
