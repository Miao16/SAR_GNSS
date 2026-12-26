"""用本次运行的中间量与 CSV 重绘报告图件。"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from scipy.interpolate import CubicSpline

from experiment import BUILD, CENTER, METHODS, MIDDLE, OUT, range_stats, scatterers, tracks
from gnss import DATA, solve
from sar import C, DR, FS, R0, TIME

FIG = Path(__file__).resolve().parent / "report/figures"
BLUE, RED, GREEN, PURPLE, INK = "#0072B2", "#D55E00", "#008565", "#994B87", "#2E3A45"
LABEL = dict(zip(METHODS, ("直线", "伪距", "平滑伪距", "载波辅助", "参考轨迹")))
COLOR = dict(zip(METHODS, (PURPLE, RED, BLUE, GREEN, INK)))
STYLE = dict(zip(METHODS, ((0, (5, 2, 1, 2)), "-", "--", "-", ":")))


def setup():
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    cjk = next((f for f in ("Noto Sans CJK SC", "Source Han Sans SC", "Microsoft YaHei",
                            "PingFang SC", "SimHei", "SimSun") if f in fonts), None)
    if not cjk:
        raise RuntimeError("绘图需安装中文字体，例如 Noto Sans CJK SC")
    plt.rcParams.update({
        "font.family": ["DejaVu Sans", cjk], "font.size": 9.3, "axes.titlesize": 10,
        "axes.spines.right": False, "axes.spines.top": False, "axes.labelcolor": INK,
        "text.color": INK, "axes.edgecolor": "#65717C", "axes.linewidth": .65,
        "xtick.color": INK, "ytick.color": INK, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "grid.color": "#D6DFE5", "grid.alpha": .7, "grid.linewidth": .5,
        "legend.fontsize": 8.4, "legend.frameon": False, "lines.linewidth": 1.35,
        "figure.constrained_layout.use": True, "pdf.fonttype": 3, "savefig.dpi": 300
    })
    FIG.mkdir(parents=True, exist_ok=True)
    (BUILD / "vector").mkdir(parents=True, exist_ok=True)


def save(fig, name):
    fig.savefig(BUILD / "vector" / (name+".pdf"), metadata={"CreationDate": None})
    fig.savefig(FIG / (name+".png"))
    plt.close(fig)


def lines(ax, xlabel, ylabel):
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.margins(x=.02)
    ax.grid(True)
    ax.set_axisbelow(True)


def db(y, ref):
    return 20*np.log10(np.maximum(abs(y)/ref, 1e-6))


def panels(data, keys, names, shape, size, ref, floor, *, sea=False):
    fig, axs = plt.subplots(*shape, figsize=size, sharex=True, sharey=True, squeeze=False)
    x, y = data["x"], data["y"]
    dx, dy = np.diff(x)[0]/2, np.diff(y)[0]/2
    for i, (ax, key, name) in enumerate(zip(axs.flat, keys, names)):
        im = ax.imshow(db(data[key], ref), extent=[x[0]-dx, x[-1]+dx, y[0]-dy, y[-1]+dy],
                       aspect="equal" if sea else "auto", origin="lower", interpolation="nearest",
                       vmin=floor, vmax=0, cmap="gray" if sea else "magma")
        ax.set_title(f"({chr(97+i)})  {name}", pad=5)
        if i % shape[1] == 0:
            ax.set_ylabel("沿轨 / m" if sea else "横向 / m")
        if i >= (shape[0]-1)*shape[1]:
            ax.set_xlabel("近距方向 / m" if sea else "沿航向 / m")
    fig.colorbar(im, ax=axs, pad=.02, aspect=28, label="相对幅度 / dB")
    return fig


def geometry():
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.25, 2.75))
    _, y, z = CENTER
    r = np.linalg.norm(CENTER)
    a.plot([y, y, 0], [z, 0, 0], "--", color=INK)
    a.plot([y, 0], [z, 0], "o-", color=BLUE, ms=4)
    a.text(y, z+18, "雷达", ha="center")
    a.text(0, 18, "目标", ha="center")
    a.text(y/2, -24, "480 m", ha="center")
    a.text(y+18, 53, "150 m")
    a.text(y/2, 127, f"{r:.2f} m", ha="center", color=BLUE)
    a.set(xlim=(-550, 65), ylim=(-68, 228), aspect="equal", anchor="N", title="(a)  正侧视截面")
    a.axis("off")
    for v, name, color, ls in ((0, "固定点", BLUE, "-"), (2.73, "同向运动点", RED, "--")):
        b.plot(TIME, np.hypot(r, (18-v)*TIME)-r, ls=ls, color=color, label=name)
    lines(b, "慢时间 / s", "相对最近斜距 / m")
    b.set_title("(b)  匀速平台的斜距变化")
    b.legend(loc="upper center")
    save(fig, "geometry")


def workflow():
    fig, ax = plt.subplots(figsize=(6.25, 3.35))
    ax.set(xlim=(0, 10), ylim=(0, 7.3))
    ax.axis("off")
    for x, color, title, source, left, right, compare, result in [
        (2.45, BLUE, "无人机观测驱动仿真", "RINEX 观测和 CODE 产品",
         "GPS 伪距与 TDCP\n候选平台轨迹", "Galileo TDCP\n参考轨迹与回波",
         "相同回波下的五种轨迹模型", "点目标聚焦与船舶速度误差"),
        (7.55, GREEN, "长江口星载实测", "同次采集的 Capella CPHD",
         "逐脉冲收发位置\n平台几何模型", "实测复频谱\n复距离像",
         "相同回波下的四种几何模型", "同景 GEO 相关性与误差敏感度")]:
        ax.text(x, 6.95, title, ha="center", color=color, weight="bold", fontsize=10)
        for dx in (-1.2, 1.2):
            ax.plot([x+dx]*2, [2.7, 5.9], lw=.8, c=color, zorder=0)
        for cx, y, width, h, title in ((x, 6, 4.6, .85, source),
                                      (x-1.2, 4.23, 2.2, 1.35, left), (x+1.2, 4.23, 2.2, 1.35, right),
                                      (x, 2.45, 4.6, .85, compare), (x, .8, 4.6, .85, result)):
            ax.add_patch(plt.Rectangle((cx-width/2, y-h/2), width, h, ec=color, fc="white", lw=.8))
            ax.text(cx, y, title, ha="center", va="center")
        ax.annotate("", (x, 1.2), (x, 2.05), arrowprops={"arrowstyle": "->", "lw": .9, "color": color})
    save(fig, "workflow")


def navigation(sol):
    t = sol["t"]-sol["t"][0]
    speed = np.linalg.norm(np.diff(sol["gal"], axis=0), axis=1)/np.diff(t)
    fig, (a, b) = plt.subplots(2, 1, sharex=True, figsize=(6.25, 3.55))
    a.plot(t[1:], speed, color=BLUE)
    b.plot(t, sol["b"]/C*1000, color=PURPLE)
    for ax in (a, b):
        ax.axvspan(60, 64, alpha=.15, color=RED)
    lines(a, "", "三维速率 / (m/s)")
    lines(b, "航段时间 / s", "接收机钟差 / ms")
    a.annotate("第 16 个孔径", (62, 18.5), (38, 19.05), arrowprops={"arrowstyle": "->", "lw": .7})
    save(fig, "flight")

    fig, (a, b) = plt.subplots(2, 1, figsize=(6.25, 3.75), sharex=True)
    for method in ("spp", "gps", "gal"):
        d = CubicSpline(t, sol[method])(sol["photo_t"]-sol["t"][0])-sol["photo"]
        for axis, r in ((a, d), (b, d-d.mean(0))):
            axis.plot(sol["photo_t"]-sol["t"][0], np.linalg.norm(r, axis=1), ls=STYLE[method],
                      color=COLOR[method], label=LABEL[method], marker=".", ms=3)
    a.legend(ncols=3, loc="upper center", bbox_to_anchor=(.5, 1.24))
    lines(a, "", "坐标差模长 / m")
    lines(b, "航段时间 / s", "去平移后 / m")
    save(fig, "photo")

    paths = tracks(sol, MIDDLE)
    fig, (a, b) = plt.subplots(2, 1, figsize=(6.25, 3.7), sharex=True)
    for key in METHODS[:-1]:
        _, r, _ = range_stats(paths[key], paths["gal"])
        axis = b if key == "gps" else a
        axis.plot(TIME, 1000*r, ls=STYLE[key], c=COLOR[key], label=LABEL[key])
    a.legend(ncols=3, loc="upper center", bbox_to_anchor=(.5, 1.22))
    b.legend(loc="upper right")
    lines(a, "", "斜距残差 / mm")
    lines(b, "孔径中心相对时间 / s", "斜距残差 / mm")
    save(fig, "residuals")

    fig, (a, b) = plt.subplots(1, 2, figsize=(6.25, 2.65))
    g = paths["gal"]
    for axis, j, label in ((a, 1, "横向偏离 / m"), (b, 2, "相对高程 / m")):
        axis.plot(g[:, 0], g[:, j]-g[:, j].mean(), c=INK, label="参考轨迹")
        axis.plot(g[:, 0], paths["line"][:, j]-g[:, j].mean(), c=RED, ls="--", label="直线拟合")
        lines(axis, "沿航向 / m", label)
    a.legend()
    save(fig, "path")


def point_figures():
    raw, rc = (np.load(BUILD / "raw.npz")[key] for key in ("raw", "profiles"))
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.25, 2.75))
    a.plot(np.arange(512)/FS*1e6, raw[len(rc)//2].real, lw=.7, color=BLUE)
    lines(a, "快时间 / μs", "实部幅度")
    a.set_title("(a)  孔径中部单脉冲")
    r = np.arange(512)*DR+R0
    im = b.imshow(db(rc[:, 240:273], abs(rc).max()), origin="lower", aspect="auto", cmap="magma",
                  extent=(r[240]-DR/2, r[272]+DR/2, -2, 2), vmin=-35, vmax=0)
    b.set(xlabel="斜距 / m", ylabel="慢时间 / s", title="(b)  距离压缩后")
    fig.colorbar(im, ax=b, label="dB", pad=.02)
    save(fig, "chirp")

    maps = np.load(BUILD / "point.npz")
    keys = ["line", "spp", "smooth", "gps"]
    save(panels(maps, keys, [LABEL[k] for k in keys], (2, 2), (6.25, 3.85),
                abs(maps["gal"]).max(), -40), "point")
    d = np.load(BUILD / "cuts.npz")
    fig, (a, b) = plt.subplots(2, 1, figsize=(6.25, 4.2))
    for key in ("spp", "smooth", "gps", "gal"):
        ax = a if key in ("spp", "smooth") else b
        ax.plot(d["x"], db(d[key], d["gal"].max()), color=COLOR[key],
                ls=STYLE[key], label=LABEL[key], lw=1.1)
    for ax, lim in ((a, 10), (b, 1)):
        lines(ax, "沿航向 / m", "相对幅度 / dB")
        ax.set(xlim=(-lim, lim), ylim=(-40, 2))
        ax.legend(ncols=2, loc="upper right")
    save(fig, "cuts")

    d = np.load(BUILD / "errors.npz")
    fig, (a, b) = plt.subplots(2, 1, figsize=(6.25, 4.4))
    for key, name, color, ls in zip(["constant", "slope", "quadratic", "wave"],
                                    ["常量", "线性", "二次", "正弦"],
                                    [INK, RED, BLUE, GREEN], ["-", "--", "-.", "-"]):
        a.plot(TIME, d[key+"_error"]*1000, label=name, color=color, ls=ls)
        b.plot(d["x"], db(d[key], d["constant"].max()), color=color, ls=ls, lw=1.1)
    a.legend(ncols=4, loc="upper center", bbox_to_anchor=(.5, 1.26))
    lines(a, "慢时间 / s", "斜距误差 / mm")
    lines(b, "沿航向 / m", "相对幅度 / dB")
    b.set(xlim=(-6, 6), ylim=(-32, 1))
    save(fig, "shapes")


def statistics():
    d = np.genfromtxt(OUT / "points.csv", delimiter=",", names=True, dtype=None, encoding="utf-8")
    fig, (a, b) = plt.subplots(2, 1, figsize=(6.25, 4.25), sharex=True)
    for key in METHODS[:-1]:
        row = d[d["method"] == key]
        for axis, col in [(a, "residual_mm"), (b, "peak_db")]:
            axis.plot(row["center_s"], row[col], color=COLOR[key], ls=STYLE[key],
                      label=LABEL[key], marker=".", ms=4, lw=1.1)
    a.set_yscale("log")
    a.legend(ncols=4, loc="upper center", bbox_to_anchor=(.5, 1.23))
    lines(a, "", "残差 RMS / mm")
    lines(b, "孔径中心时刻 / s", "相对峰值 / dB")
    save(fig, "windows")

    fig, (a, b) = plt.subplots(1, 2, figsize=(6.25, 3.1))
    for axis, keys, lim in [(a, METHODS[:3], (-43, 0)), (b, ["gps"], (-1.7, 0))]:
        axis.plot(lim, lim, "--", color=INK, lw=1)
        for key, marker in zip(keys, ("o", "x", "+")):
            r = d[d["method"] == key]
            axis.scatter(20*np.log10(r["coherence"]), r["peak_db"], color=COLOR[key],
                         label=LABEL[key], s=14, marker=marker, lw=.9)
        lines(axis, "相干系数换算值 / dB", "切片峰值 / dB")
        axis.set(xlim=lim, ylim=lim, aspect="equal")
        axis.legend(loc="lower right", fontsize=8)
    save(fig, "coherence")

    s = np.loadtxt(OUT / "sampling.csv", skiprows=1, delimiter=",")
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.25, 2.8))
    for axis, col, name in ((a, 2, "残差 RMS / mm"), (b, 3, "相干系数")):
        groups = [s[s[:, 1] == r, col] for r in (.5, 1, 2.5, 5)]
        axis.boxplot(groups, tick_labels=["0.5", "1", "2.5", "5"], widths=.5,
                     medianprops={"color": RED, "linewidth": 2},
                     boxprops={"color": BLUE}, flierprops={"markersize": 3})
        lines(axis, "轨迹采样率 / Hz", name)
    a.set_yscale("log")
    save(fig, "sampling")


def boat_figures():
    boat = np.load(BUILD / "boat.npz")
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.25, 2.6), width_ratios=[1.05, 1.2])
    pts = scatterers()
    a.scatter([x for x, _, _ in pts], [y for _, y, _ in pts],
              s=[38*abs(z)**2 for _, _, z in pts], color=BLUE, edgecolor=INK, lw=.5)
    lines(a, "沿航向 / m", "横向 / m")
    a.set(xlim=(-12, 12), ylim=(-4, 4), title="(a)  合成船舶散射点")
    b.plot(boat["coarse"], boat["cost"], "o-", color=BLUE, ms=3)
    b.scatter(boat["speed"], boat["fine_cost"].min(), s=28, color=RED, zorder=3)
    b.axvline(boat["truth"], color=INK, ls=":", lw=1)
    b.annotate(f"{boat['speed']:.2f} m/s", xy=(boat["speed"], boat["fine_cost"].min()),
               xytext=(3.13, 6.38), arrowprops={"arrowstyle": "->", "lw": .7})
    lines(b, "假设速度 / (m/s)", "图像熵 / nat")
    b.set_title("(b)  粗搜索与精搜索最优点")
    save(fig, "velocity")

    save(panels(boat, ["static", "estimated", "reference"],
                ["仅补偿平台运动", "加入估计船速", "参考轨迹与设定船速"],
                (3, 1), (6.25, 5.25), abs(boat["reference"]).max(), -32), "boat")
    a = np.load(BUILD / "cross.npz")
    save(panels(a, ["wrong", "right"], ["仅估计沿航向速度", "使用已知二维速度"],
                (2, 1), (6.25, 3.6), abs(a["right"]).max(), -32), "cross")

    data = np.loadtxt(OUT / "boats.csv", skiprows=1, delimiter=",")
    fig, (a, b) = plt.subplots(2, 1, sharex=True, figsize=(6.25, 3.6))
    a.axhline(0, color=INK, ls="--", lw=.9)
    a.plot(data[:, 0], data[:, 2]-data[:, 1], "o-", ms=3, c=BLUE)
    lines(a, "", "速度误差 / (m/s)")
    for j, name, color, style in ((3, "静止假设", RED, "-"), (4, "估计船速", GREEN, "-"),
                                  (6, "参考解", INK, "--")):
        b.plot(data[:, 0], data[:, j], color=color, label=name, ls=style)
    b.legend(ncols=3, loc="center")
    lines(b, "孔径中心时刻 / s", "图像熵 / nat")
    save(fig, "speeds")


def estuary_figures():
    sea = dict(np.load(BUILD / "real.npz"))
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.25, 2.7))
    for key, label, color, style in (("chord", "端点弦线", RED, "-"),
                                      ("auto", "自聚焦后", GREEN, "--"), ("curve", "二次插值", BLUE, ":")):
        a.plot(sea["t"], sea[key+"_error"]*1000, color=color, label=label, ls=style)
    lines(a, "孔径中心相对时间 / s", "中心斜距差 / mm")
    a.legend(loc="upper center", bbox_to_anchor=(.5, .88))
    b.plot(sea["grid"], sea["cost"], color=BLUE)
    amp = sea["delta"].max()
    b.scatter([amp], [min(sea["cost"])], color=RED, s=25, zorder=5)
    b.annotate(f"{amp:.3f} m", (amp, sea["cost"].min()), (-.25, 4.68), arrowprops={"arrowstyle": "->", "lw": .7})
    lines(b, "候选改正量 / m", "左半区图像熵 / nat")
    save(fig, "bow")

    mm, eta, peak, h = sea["sensitivity"].T
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.25, 2.8))
    a.plot(mm, 20*np.log10(eta), "--", color=INK, label="理想相干和")
    a.plot(mm, peak, "o-", ms=3, color=BLUE, label="实测回波")
    a.legend(loc="lower center")
    b.plot(mm, h, "o-", ms=3, color=RED)
    for axis, label in ((a, "相对峰值 / dB"), (b, "图像熵 / nat")):
        lines(axis, "带符号的二次项 RMS / mm", label)
    save(fig, "sensitivity")

    names = ["端点弦线", "弦线与回波自聚焦", "三点二次插值", "逐脉冲轨迹"]
    save(panels(sea, ["chord", "auto", "curve", "full"], names,
                (2, 2), (6.25, 5.35), abs(sea["full"]).max(), -40, sea=True), "estuary")
    names = ["端点弦线", "仅校正距离门", "仅校正相位", "距离门与相位同时校正"]
    save(panels(sea, ["chord", "gate", "phase", "full"], names,
                (2, 2), (6.25, 5.35), abs(sea["full"]).max(), -40, sea=True), "ablation")

    geo = np.roll(sea["geo"], sea["shift"], axis=(0, 1)).copy()
    dx = int(sea["shift"][1])
    geo[:, :dx] = np.nan
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.25, 2.95), sharey=True)
    for axis, im, title in ((a, abs(sea["full"]), "(a)  逐脉冲轨迹重建"), (b, geo, "(b)  同景 GEO 平移后")):
        axis.imshow(db(im, np.nanmax(im)), extent=(-120.5, 120.5, -100.5, 100.5),
                    cmap="gray", origin="lower", vmin=-40, vmax=0)
        axis.add_patch(plt.Rectangle((-100, -80), 200, 160, ec="#E69F00", lw=.8, fill=False))
        axis.plot([0, 0], [-80, 80], color="#56B4E9", ls="--", lw=1)
        axis.set(title=title, xlabel="近距方向 / m")
    a.set_ylabel("沿轨 / m")
    save(fig, "geo")

    with np.load(DATA / "estuary.npz") as d:
        fig, (a, b) = plt.subplots(1, 2, figsize=(6.25, 3.1))
        r = (d["gate"]+np.arange(d["rc"].shape[1]))*d["dr"]
        rc = abs(d["rc"])
        img = a.imshow(db(rc.reshape(512, 12, -1).mean(1), np.percentile(rc, 99.98)),
                       origin="lower", aspect="auto", cmap="magma", vmin=-34, vmax=0,
                       extent=(r[0], r[-1], sea["t"][0], sea["t"][-1]))
        a.set(xlabel="相对参考点的斜距 / m", ylabel="孔径中心相对时间 / s", title="(a)  距离像序列")
        fig.colorbar(img, ax=a, label="dB", pad=.025)
        dt = sea["t"]
        platform = ((d["tx"]+d["rx"])/2-d["origin"]) @ d["axes"].T
        sp = (d["srp"]-d["origin"]) @ d["axes"].T
        b.plot(dt, (platform[:, 1]-platform[0, 1])/1000, color=BLUE, label="平台")
        b.plot(dt, (sp[:, 1]-sp[0, 1])/1000, color=RED, ls="--", label="场景参考点")
        lines(b, "孔径中心相对时间 / s", "沿轨位移 / km")
        b.legend()
        b.set_title("(b)  两条轨迹")
        save(fig, "cphd")


def draw(solution):
    setup()
    geometry()
    workflow()
    navigation(solution)
    point_figures()
    statistics()
    boat_figures()
    estuary_figures()


if __name__ == "__main__":
    draw(solve())
