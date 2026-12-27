# GNSS 轨迹与机载 SAR 运动补偿

比较双频伪距和历元间载波相位差分（TDCP）对无人机 SAR 聚焦的影响。实验使用 5 Hz 无人机 GNSS 实测观测、仿真点目标和运动船舶回波，另含星载 CPHD 对照。

采用 Python 3.12。数据来源、许可和文件说明见 [data/README.md](data/README.md)。

```bash
python -m pip install -r requirements.txt
python prepare.py
python -m unittest discover -s tests
python run.py
```

`gnss.py` 实现轨迹估计，`sar.py` 实现距离压缩与时域反投影，`experiment.py` 定义对照实验。数值表保存在 `results/`，图件保存在 `report/figures/`。数据和实验产物均在本地生成。
