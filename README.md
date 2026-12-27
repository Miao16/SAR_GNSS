# 无人机 SAR 成像中的 GNSS 轨迹误差与运动补偿

同一段回波采用不同的飞行轨迹聚焦，分别考察距离门选取和相位校正的作用。

- 以无人机实测 GNSS 观测驱动单点和双点仿真，比较双频伪距、平滑伪距和历元间载波相位差分（TDCP）。另用运动目标检验静止场景假设。
- 以另一架无人机的实测雷达回波和同步位置序列重建图像，比较直线近似、不同密度的位置节点与逐扫频位置。

## 运行

采用 Python 3.12。绘图需要宋体（SimSun）和 Times New Roman。[样本说明](data/README.md)记录来源、许可和时间坐标约定。

```bash
python -m pip install -r requirements.txt
python prepare.py
python -m unittest discover -s tests
python run.py
```

首次准备样本需要联网。之后可离线运行。数值表写入 `results/`，PNG 图件写入 `report/figures/`，中间数组和矢量图写入 `build/`。如只需重绘，运行 `python figures.py`。

`gnss.py` 估计轨迹，`sar.py` 处理距离像和反投影，`experiment.py` 定义对照条件。仓库只维护源代码、测试和复现说明。
