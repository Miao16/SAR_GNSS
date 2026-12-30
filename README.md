# 无人机 SAR 运动补偿中的 GNSS 定位与航迹重建

同一条测线的 POS 位置记录缺失后，用段外位置和保留的姿态重建航迹，以同一批实测回波比较成像。另用独立航次的 GNSS 观测驱动点目标仿真，区分短时位移误差造成的移位与散焦。

## 运行

采用 Python 3.12。绘图需要宋体（SimSun）和 Times New Roman。[数据说明](data/README.md)列出来源、许可、坐标系、时标及检验方法。

```bash
python -m pip install -r requirements.txt
python prepare.py
python -m unittest discover -s tests
python run.py
```

首次准备数据需要联网，预留约 4 GB 空间。完整的时域反投影在 CPU 上需要数十分钟，具体时间取决于硬件。数值表写入 `results/`，图件写入 `report/figures/` 和 `build/vector/`。已有中间数组时，运行 `python figures.py` 可重新绘图。

## 实验

- `gap.py` 用前 16 s 拟合姿态修正系数。在后续 8 个互不重叠的 4 s 孔径中，分别遮蔽 0.25、0.50、1.00、1.50 和 2.00 s 的位置，比较直线、三次样条、双端速度约束和姿态辅助重建。
- `experiment.py` 和 `sar.py` 在固定网格上形成复图像。`gaps.csv` 对比航迹误差、接缝速度差和图像恢复程度。`gap_channels.csv` 单独替换样条给出的取样距离或相位，`radar_windows.csv` 比较 12 个完整孔径的运动补偿。
- `gnss.py` 由双频伪距和历元间载波相位差分估计航迹。点目标实验用同机 Galileo 航迹生成仿真回波，按 30 个孔径比较 GPS 航迹的成像结果。

早期的运动目标仿真可用 `python run.py --ship` 单独运行。

公开仓库只维护源代码、测试与复现说明。
