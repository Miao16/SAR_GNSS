"""用本次运行的中间量与 CSV 重绘报告图件。"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from scipy.interpolate import CubicSpline

from experiment import (BUILD, MIDDLE, METHODS, OUT, SWEEPS, range_stats, scatterers, scene_positions,
                        survey_tracks, tracks, two_points)
from gap import BEFORE, CROSS_LENGTHS, SIDE, fill_gap
from gnss import solve
from prepare import read_radar
from sar import BW, C, DR, K, R0, TIME, backproject, pulse_terms

FIG = Path(__file__).resolve().parent / "report/figures"
INK, ORANGE, SKY, GREEN = "#000000", "#E69F00", "#56B4E9", "#009E73"
YELLOW, BLUE, RED, PURPLE = "#F0E442", "#0072B2", "#D55E00", "#CC79A7"
AMPLITUDE = LinearSegmentedColormap.from_list(
    "amplitude", [(0, INK), (.44, BLUE), (.76, SKY), (1, YELLOW)])
LABEL = dict(zip(METHODS, ("直线", "伪距", "平滑伪距", "载波辅助", "参考轨迹")))
COLOR = dict(zip(METHODS, (PURPLE, ORANGE, GREEN, BLUE, INK)))
STYLE = dict(zip(METHODS, ("-.", "--", (0, (4, 1, 1, 1, 1, 1)), "-", ":")))


def setup():
    if not any(f.name == "SimSun" for f in font_manager.fontManager.ttflist):
        for path in font_manager.findSystemFonts():
            if Path(path).name.lower() == "simsun.ttc":
                font_manager.fontManager.addfont(path)
    fonts = ["Times New Roman", "SimSun"]
    for font in fonts:
        font_manager.findfont(font, fallback_to_default=False)
    plt.rcParams.update({
        "font.family": fonts, "font.size": 10, "axes.titlesize": 10.5,
        "mathtext.fontset": "custom", "mathtext.rm": fonts[0], "mathtext.cal": fonts[0],
        "mathtext.it": "Times New Roman:italic", "mathtext.bf": "Times New Roman:bold",
        "axes.spines.right": False, "axes.spines.top": False, "axes.labelcolor": INK,
        "text.color": INK, "axes.edgecolor": INK, "axes.linewidth": .65,
        "xtick.color": INK, "ytick.color": INK, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "grid.color": INK, "grid.alpha": .13, "grid.linewidth": .5,
        "legend.fontsize": 9.2, "legend.frameon": False, "lines.linewidth": 1.35,
        "figure.constrained_layout.use": True, "pdf.fonttype": 42, "savefig.dpi": 300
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


def panels(data, keys, names, shape, size, ref, floor, *, measured=False):
    fig, axs = plt.subplots(*shape, figsize=size, sharex=True, sharey=True, squeeze=False)
    x, y = data["x"], data["y"]
    dx, dy = np.diff(x)[0]/2, np.diff(y)[0]/2
    for i, (ax, key, name) in enumerate(zip(axs.flat, keys, names)):
        im = ax.imshow(db(data[key], ref), extent=[x[0]-dx, x[-1]+dx, y[0]-dy, y[-1]+dy],
                       aspect="equal" if measured else "auto", origin="lower", interpolation="nearest",
                       vmin=floor, vmax=0, cmap=AMPLITUDE)
        ax.set_title(f"({chr(97+i)})  {name}", pad=5)
        if i % shape[1] == 0:
            ax.set_ylabel("切向 / m" if measured else "横向 / m")
        if i >= (shape[0]-1)*shape[1]:
            ax.set_xlabel("地面径向 / m" if measured else "沿航向 / m")
    fig.colorbar(im, ax=axs, pad=.02, aspect=28, label="相对幅度 / dB")
    return fig


def sensitivity():
    # 矩形频谱的理想距离响应与两支等长相量的归一化合成幅度。
    limit = np.pi/K
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.25, 2.7), sharey=True)
    r = np.linspace(-1.3, 1.3, 1001)
    a.plot(r, abs(np.sinc(2*BW*r/C)), color=ORANGE, lw=1.8)
    a.axvspan(0, 2*limit, color=SKY, alpha=.55)
    a.annotate("右图范围", (.01, .77), (-1.21, .68), arrowprops={"arrowstyle": "->"})
    a.set(title="(a)  距离压缩的包络", ylim=(-.04, 1.1))
    lines(a, "取样偏差 / m", "归一化幅度")
    e = np.linspace(0, 2*limit, 501)
    b.plot(e*1000, abs(np.sinc(2*BW*e/C)), "--", c=ORANGE, lw=1.8)
    b.plot(e*1000, abs(np.cos(K*e/2)), c=BLUE, lw=1.6)
    b.plot([limit*1000]*2, [0, .45], ":", c=RED)
    b.scatter(limit*1000, 0, c=RED, s=18, zorder=3)
    b.text(limit*1000, .87, "包络幅度", ha="center")
    b.text(limit*1000, .61, "相干合成幅度", ha="center", color=BLUE)
    b.text(limit*1000+2.5, .13, f"{limit*1000:.1f} mm", color=RED)
    b.set(title="(b)  厘米级斜距误差的影响")
    lines(b, "相对斜距误差 / mm", "")
    save(fig, "sensitivity")


def geometry():
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.22, 2.35))
    for ax in (a, b):
        ax.set(xlim=(0, 10), ylim=(0, 6.3), aspect="equal")
        ax.axis("off")
    a.set_title("(a)  同一地物的多次观测（俯视）")
    b.set_title("(b)  孔径中点的侧视几何")
    plane = np.array([[9, 0], [5, 1], [2, 1], [-2, 7], [-4, 7], [-2, 1], [-6, 1], [-7, 3],
                      [-8, 3], [-7, 0], [-8, -3], [-7, -3], [-6, -1], [-2, -1], [-4, -7],
                      [-2, -7], [2, -1], [5, -1]])*.061
    a.annotate("", (9.9, 1.5), (.2, 1.5), arrowprops=dict(arrowstyle="->", color=INK))
    for x, label in ((1.45, "前段"), (5., "中点"), (8.55, "后段")):
        a.plot([x, 5], [1.5, 5.2], color=BLUE, ls="-" if x == 5 else "--", lw=1)
        a.add_patch(plt.Polygon(plane+[x, 1.5], color=INK, zorder=3))
        a.text(x, .38, label, ha="center")
    a.scatter(5, 5.2, color=RED, s=25, zorder=3)
    a.text(5, 5.72, "固定散射点 P", ha="center")
    a.text(5.22, 3.65, "地距", va="center")
    b.fill_between([.25, 9.75], .7, 1.1, color=GREEN, alpha=.18)
    b.plot([.25, 9.75], [1.1]*2, color=INK, lw=.8)
    b.plot([1.6, 1.6], [1.1, 4.8], color=INK, ls="--", lw=.9)
    b.plot([1.6, 8.7], [4.8, 1.1], c=BLUE)
    b.scatter([1.6, 8.7], [4.8, 1.1], s=26, c=[BLUE, RED], zorder=3)
    b.text(1.6, 5.32, "相位中心", ha="center")
    b.text(1.25, 2.92, "高度 H", rotation=90, ha="right", va="center")
    b.text(5.36, 3.44, "斜距 R", ha="center", color=BLUE, rotation=-27)
    b.text(8.96, 1.5, "P", color=RED)
    b.text(5.15, .18, "地距 D", ha="center")
    save(fig, "geometry")


def branches():
    fig, ax = plt.subplots(figsize=(6.25, 2.7))
    ax.set(xlim=(0, 17), ylim=(0, 7.15), aspect="equal")
    ax.axis("off")
    ax.text(1.8, 6.68, "同一像素的预测斜距", ha="center")
    ax.text(7, 6.68, "单次观测的两项计算", ha="center")
    ax.text(13.35, 6.68, "反投影", ha="center")
    ax.plot([0, 17], [6.22]*2, lw=.6, color=INK, alpha=.4)
    for y, name, symbol, color in [(4.86, "基准轨迹 A", "A", ORANGE),
                                   (1.60, "替代轨迹 B", "B", BLUE)]:
        ax.text(1.8, y+.17, name, ha="center")
        ax.text(1.8, y-.55, f"$R_{symbol}$", ha="center", fontsize=12)
        ax.annotate("", (4.65, y), (3.12, y), arrowprops=dict(arrowstyle="->", color=color, lw=1.5))
        ax.plot([9.4, 11, 11], [y, y, 3.23+np.sign(y-3.23)*.42], c=color)
    r = np.linspace(-1.8, 1.8, 301)
    ax.plot(7+r, 4.23+1.52*abs(np.sinc(r)), c=INK, lw=1)
    ax.vlines(7.25, 4.23, 4.23+1.52*np.sinc(.25), color=ORANGE, ls="--")
    ax.scatter(7.25, 4.23+1.52*np.sinc(.25), s=22, c=ORANGE, zorder=3)
    ax.text(7, 3.63, "选取复回波样本", ha="center")
    ax.add_patch(plt.Circle((7, 1.76), .87, fill=False, color=INK, alpha=.32, lw=.8))
    for u, v, c in [(.87, 0, INK), (.26, .83, BLUE)]:
        ax.arrow(7, 1.76, u, v, width=.024, head_width=.17, length_includes_head=True, color=c)
    ax.text(7, .14, "计算相位校正因子", ha="center")
    ax.add_patch(plt.Circle((11, 3.23), .42, fill=False, color=INK, lw=1))
    ax.text(11, 3.23, "×", ha="center", va="center", fontsize=14)
    ax.annotate("", (16.8, 3.23), (11.45, 3.23), arrowprops=dict(arrowstyle="->", lw=1.1))
    ax.text(14.1, 3.6, "跨脉冲相干叠加", ha="center")
    ax.text(14.1, 2.45, "像素复幅度", ha="center")
    save(fig, "branches")


def study_design():
    fig, axes = plt.subplots(1, 2, figsize=(6.25, 3.9))
    lanes = [
        ("实测回波与航迹重建", "同航次位置、姿态及雷达回波", "前段标定系数\n后段遮蔽位置",
         "实测差频信号\n复距离像", "比较重建与完整航迹的成像结果", "斜距误差与幅度图误差", BLUE),
        ("实测 GNSS 驱动的点目标仿真", "另一航次 GNSS 观测（5 Hz）", "GPS 伪距定位\n载波辅助定位",
         "Galileo 参考航迹\n点目标仿真回波", "比较已知位置处的地物响应", "峰值、峰位与双点分辨", GREEN)]
    for ax, (title, source, paths, echo, scope, metrics, color) in zip(axes, lanes):
        ax.set(xlim=(0, 10), ylim=(0, 13))
        ax.axis("off")

        def block(x, y, width, height, label, edge):
            ax.add_patch(plt.Rectangle((x-width/2, y-height/2), width, height,
                                       fc="white", ec=edge, lw=.85))
            ax.text(x, y, label, ha="center", va="center", linespacing=1.45, fontsize=9.5)

        ax.text(5, 12.5, title, ha="center", color=color, fontsize=11)
        block(5, 11, 9.6, 1.2, source, color)
        for x, label in [(2.45, paths), (7.55, echo)]:
            block(x, 8.35, 4.5, 2, label, color)
            for start, end in [(10.4, 9.35), (7.35, 6.3)]:
                ax.annotate("", (x, end), (x, start), arrowprops={"arrowstyle": "->", "lw": .9})
        block(5, 4.84, 9.6, 2.92, "", INK)
        ax.text(5, 5.65, "反投影成像与运动补偿", ha="center", va="center")
        for x, name, c in [(2.7, "距离取样", ORANGE), (7.3, "相位校正", BLUE)]:
            block(x, 4.33, 4.1, 1.18, name, c)
        ax.annotate("", (5, 2.32), (5, 3.38), arrowprops={"arrowstyle": "->", "lw": .9})
        block(5, 1.25, 9.6, 2.14, scope+"\n"+metrics, color)
    save(fig, "study_design")


def shift_and_blur(profiles, pos):
    fig, axes = plt.subplots(2, 3, figsize=(6.25, 3.65), sharey="row", height_ratios=[.8, 1.2])
    unit = pos/np.linalg.norm(pos, axis=1)[:, None]
    y = np.arange(-40, 41)/25
    with np.load(BUILD / "errors.npz") as d, np.load(BUILD / "cuts.npz") as cuts:
        sel = np.where(abs(d["x"]) <= 2.4)[0][::2]
        x = d["x"][sel]
        dx, dy = np.diff(x)[0]/2, np.diff(y)[0]/2
        cases = [("gal", "(a)  无附加误差", INK), ("slope", "(b)  线性误差", ORANGE),
                 ("quadratic", "(c)  二次误差", BLUE)]
        for (a, b), (key, name, color) in zip(axes.T, cases):
            e = np.zeros_like(TIME) if key == "gal" else d[key+"_error"]
            a.plot(TIME, 1000*e, color=color, lw=1.6)
            a.set(title=name, ylim=(-50, 50), yticks=(-40, 0, 40), xticks=(-2, 0, 2))
            lines(a, "相对孔径中心时间 / s", "")
            z = backproject(profiles, pos+e[:, None]*unit, x, y[:, None])
            # 二维图中央一行与独立计算的方位切片采用相同网格点。
            expected = cuts[key] if key == "gal" else d[key]
            np.testing.assert_allclose(abs(z[len(y)//2]), expected[sel], atol=1e-8)
            im = b.imshow(db(z, cuts["gal"].max()), cmap=AMPLITUDE, origin="lower", aspect="auto",
                          extent=(x[0]-dx, x[-1]+dx, y[0]-dy, y[-1]+dy),
                          vmin=-32, vmax=0, interpolation="nearest")
            b.plot(0, 1.42, "v", color="white", ms=4)
            b.set(xlabel="沿航向 / m", xticks=(-2, 0, 2), yticks=(-1, 0, 1))
    axes[0, 0].set_ylabel("斜距误差 / mm")
    axes[1, 0].set_ylabel("横向 / m")
    fig.colorbar(im, ax=axes[1], pad=.02, aspect=16, label="相对幅度 / dB")
    save(fig, "shift_blur")


def alignment(sol):
    pos = tracks(sol, MIDDLE)
    r = np.linalg.norm(pos["gal"], axis=1)
    with np.load(BUILD / "raw.npz") as d:
        raw = d["profiles"]
    shift_and_blur(raw, pos["gal"])
    bins = R0 + np.arange(raw.shape[1])*DR/4
    delta = np.linspace(-2.5, 2.5, 121)
    aligned = np.array([np.interp(ri+delta, bins, row) for ri, row in zip(r, raw)])
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.22, 2.75), sharey=True)
    peak = abs(raw).max()
    keep = (bins >= 501) & (bins <= 506)
    for ax, data, x in [(a, raw[:, keep], bins[keep]), (b, aligned, delta)]:
        dx = (x[1]-x[0])/2
        m = ax.imshow(db(data, peak), extent=(x[0]-dx, x[-1]+dx, -2, 2), aspect="auto",
                      origin="lower", vmin=-28, vmax=0, cmap=AMPLITUDE, interpolation="nearest")
    a.plot(r, TIME, "--", color=INK, lw=1.1)
    a.set(xlabel="斜距 / m", ylabel="慢时间 / s", title="(a)  距离压缩后")
    b.set(xlabel="相对预测斜距 / m", title="(b)  按参考轨迹对齐后")
    fig.colorbar(m, ax=[a, b], pad=.02, label="相对幅度 / dB")
    save(fig, "alignment")

    fig, axs = plt.subplots(1, 3, figsize=(6.22, 2.28))
    for ax, key, title in zip(axs, ("spp", "gps", "gal"), ("(a)  伪距", "(b)  载波辅助", "(c)  参考轨迹")):
        z = np.array(list(pulse_terms(raw, pos[key], 0., 0., R0, DR/4, K)))
        z = z/abs(z)
        mean = z.mean()
        ax.add_patch(plt.Circle((0, 0), 1, fill=False, ec=INK, alpha=.28, lw=.9))
        ax.axhline(0, color=INK, alpha=.28, lw=.6)
        ax.axvline(0, color=INK, alpha=.28, lw=.6)
        ax.scatter(z.real, z.imag, c=BLUE, s=4, alpha=.32, edgecolors="none")
        ax.plot([0, mean.real], [0, mean.imag], "-", lw=1.8, color=ORANGE)
        ax.plot(mean.real, mean.imag, "o", color=ORANGE, ms=4)
        ax.set(xlim=(-1.15, 1.15), ylim=(-1.5, 1.15), aspect="equal", title=title)
        ax.text(0, -1.39, f"平均向量长度  {abs(mean):.3f}", ha="center")
        ax.axis("off")
    save(fig, "phasors")


def aperture():
    r, profile, x, short, full = two_points()
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.22, 2.65))
    a.plot(r, db(profile, profile.max()), color=BLUE)
    a.set(title="(a)  单次观测的距离响应", xlim=(499.5, 506.5), ylim=(-32, 2))
    lines(a, "斜距 / m", "归一化幅度 / dB")
    for dx in (-0.25, 0.25):
        b.axvline(dx, color=INK, ls=":", lw=.9)
    b.plot(x, db(short, short.max()), "--", c=ORANGE, label="1 s")
    b.plot(x, db(full, full.max()), c=BLUE, label="4 s")
    b.set(title="(b)  两种孔径时长的方位响应", ylim=(-32, 2))
    b.legend(loc="upper right")
    lines(b, "沿航向 / m", "归一化幅度 / dB")
    save(fig, "aperture")


def navigation(sol):
    t = sol["t"]-sol["t"][0]
    speed = np.linalg.norm(np.diff(sol["gal"], axis=0), axis=1)/np.diff(t)
    fig, (a, b) = plt.subplots(2, 1, sharex=True, figsize=(6.25, 3.55))
    a.plot(t[1:], speed, color=BLUE)
    b.plot(t, sol["b"]/C*1000, color=PURPLE)
    for ax in (a, b):
        ax.axvspan(60, 64, alpha=.45, color=YELLOW)
    lines(a, "", "三维速率 / (m/s)")
    lines(b, "航段时间 / s", "接收机钟差 / ms")
    a.annotate("第 16 个孔径", (62, 19), (38, 19.05), arrowprops={"arrowstyle": "->", "lw": .7})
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
    dt = t-MIDDLE
    nodes = CubicSpline(TIME, g)(dt[abs(dt) <= TIME.max()])
    for axis, j, label in ((a, 1, "横向偏离 / m"), (b, 2, "相对高程 / m")):
        axis.plot(g[:, 0], g[:, j]-g[:, j].mean(), c=INK, label="参考轨迹")
        axis.plot(nodes[:, 0], nodes[:, j]-g[:, j].mean(), "o", ms=3, mfc="white", mec=BLUE, label="5 Hz 节点")
        axis.plot(paths["line"][:, 0], paths["line"][:, j]-g[:, j].mean(), c=PURPLE, ls="-.", label="匀速直线")
        lines(axis, "沿航向 / m", label)
    a.legend(ncols=3, loc="lower center", bbox_to_anchor=(1.08, 1.01))
    save(fig, "path")


def point_figures():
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

    peak = d["gal"].max()
    d = np.load(BUILD / "errors.npz")
    fig, (a, b) = plt.subplots(2, 1, figsize=(6.25, 4.4))
    for key, name, color, ls in zip(["constant", "slope", "quadratic", "wave"],
                                    ["常量", "线性", "二次", "正弦"],
                                    [INK, ORANGE, BLUE, GREEN], ["-", "--", "-.", ":"]):
        a.plot(TIME, d[key+"_error"]*1000, label=name, color=color, ls=ls)
        b.plot(d["x"], db(d[key], peak), color=color, ls=ls, lw=1.1)
    a.legend(ncols=4, loc="upper center", bbox_to_anchor=(.5, 1.26))
    lines(a, "慢时间 / s", "斜距误差 / mm")
    lines(b, "沿航向 / m", "相对幅度 / dB")
    b.set(xlim=(-6, 6), ylim=(-32, 1))
    save(fig, "shapes")


def statistics():
    with np.load(BUILD / "pairs.npz") as d:
        x, profiles = d["x"], d["profiles"]
    rows = np.genfromtxt(OUT / "pairs.csv", delimiter=",", names=True, dtype=None, encoding="utf-8")
    t = rows["center_s"][rows["method"] == "gal"]
    ref = profiles[rows["method"] == "gal"].max(axis=1, keepdims=True)
    dx, dt = np.diff(x)[0]/2, np.diff(t)[0]/2
    fig, axs = plt.subplots(1, 3, figsize=(6.25, 3.35), sharey=True)
    for ax, key in zip(axs, ("spp", "gps", "gal")):
        im = ax.imshow(db(profiles[rows["method"] == key], ref), aspect="auto", origin="lower",
                       extent=(x[0]-dx, x[-1]+dx, t[0]-dt, t[-1]+dt),
                       vmin=-32, vmax=0, cmap=AMPLITUDE, interpolation="nearest")
        ax.set(title=LABEL[key], xlabel="沿航向 / m")
    axs[0].set_ylabel("孔径中心时刻 / s")
    fig.colorbar(im, ax=axs, pad=.02, label="相对幅度 / dB")
    save(fig, "pairs")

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


def compensation():
    sim = np.genfromtxt(OUT / "channels.csv", delimiter=",", names=True, dtype=None, encoding="utf-8")
    real = np.genfromtxt(OUT / "radar_windows.csv", delimiter=",", names=True, dtype=None, encoding="utf-8")
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.25, 3.15))
    cases = [("gps", "spp", "gate", "仅距离门", ORANGE, "s", "--"),
             ("spp", "gps", "phase", "仅相位", BLUE, "o", "-"),
             ("gps", "gps", "full", "同时更新", INK, "^", ":")]
    for gate, phase, key, label, color, marker, style in cases:
        r = sim[(sim["gate"] == gate) & (sim["phase"] == phase)]
        d = real[real["method"] == key]
        for ax, x, y in [(a, r["center_s"], r["gain_db"]), (b, d["start_s"]+2, d["gain_db"])]:
            ax.plot(x, y, ls=style, c=color, marker=marker, ms=3.5, lw=1, mfc="white", label=label)
    a.set_title("(a)  点目标仿真（以伪距为基准）")
    b.set_title("(b)  实测回波（以直线为基准）")
    b.set_xticks([2, 10, 18, 26, 34, 42, 46])
    for ax in (a, b):
        lines(ax, "孔径中心时刻 / s", "相对峰值增益 / dB")
        ax.axhline(0, c=INK, lw=.7, zorder=1)
    fig.legend(*a.get_legend_handles_labels(), ncols=3, loc="outside upper center")
    save(fig, "compensation")


def position_record(d, dt):
    t = (d["counts"]-d["counts"][0])*dt
    pos = d["pos"].astype(float)-d["pos"][0]
    fig, (a, b, c) = plt.subplots(3, 1, figsize=(6.25, 4.6), sharex=True)
    a.plot(t, pos[:, 1], c=INK)
    b.plot(t, pos[:, 0], label="第一水平轴", c=BLUE)
    b.plot(t, pos[:, 2], label="高程", c=RED, ls="--")
    b.legend(ncols=2, loc="upper left")
    c.plot(t, np.degrees(np.unwrap(d["att"][:, 2].astype(float))), color=GREEN)
    for ax, label in zip((a, b, c), ("第二水平轴 / m", "位移 / m", "天线航向 / (°)")):
        lines(ax, "", label)
        ax.axvspan(0, BEFORE*dt, fc=SKY, alpha=.14)
        ax.axvspan(48, t[-1], fc=INK, alpha=.09)
        ax.set_xticks(np.arange(0, 49, 4))
        ax.set_xlim(0, 51.2)
    a.text(8, -205, "标定段", color=BLUE, ha="center")
    a.text(32, -45, "检验段", ha="center")
    c.set_xlabel("相对时间 / s")
    save(fig, "pos_record")


GAP_STYLES = [("linear", "直线插值", PURPLE, "-.", "D"), ("spline", "三次样条", ORANGE, "--", "s"),
              ("hermite", "双端速度约束", GREEN, ":", "^"), ("assisted", "姿态辅助", BLUE, "-", "o")]


def gap_paths(d, dt):
    p = scene_positions(d["pos"])[BEFORE:BEFORE+SWEEPS]
    att = d["att"][BEFORE:BEFORE+SWEEPS]
    coeff = np.loadtxt(OUT / "calibration.csv", skiprows=1, delimiter=",")
    t = (np.arange(SWEEPS)+BEFORE)*dt
    r = np.linalg.norm(p, axis=1)
    fig, (a, b) = plt.subplots(2, 1, figsize=(6.22, 4), sharex=True)
    errors, axes = plt.subplots(2, 1, figsize=(6.22, 4.05))
    for i, width in enumerate(CROSS_LENGTHS):
        lo, hi = (SWEEPS-width)//2, (SWEEPS+width)//2
        masked = p.copy()
        masked[lo+1:hi] = np.nan
        estimates = fill_gap(masked, att, lo, hi, dt, coeff)
        z = slice(lo, hi+1)
        ax = axes[i]
        ax.axhline(0, color=INK, lw=.8)
        for key, label, color, style, _ in GAP_STYLES:
            dr = np.linalg.norm(estimates[key], axis=1)-r[lo+1:hi]
            ax.plot(t[z], np.r_[0, dr, 0]*1000, color=color, ls=style, label=label)
        ax.set_title(f"({chr(97+i)})  位置缺口 {width*dt:.0f} s")
        lines(ax, "相对时间 / s", "斜距误差 / mm")
        if i == 0:
            u = (np.arange(len(p))-lo)/(hi-lo)
            chord = np.linalg.norm(p[lo]+u[:, None]*(p[hi]-p[lo]), axis=1)
            view = slice(lo-150, hi+151)
            a.plot(t[view], (np.linalg.norm(masked[view], axis=1)-chord[view])*1000,
                   color=INK, label="段外位置")
            a.plot(t[z], (r[z]-chord[z])*1000, color=RED, ls="--", label="留出位置")
            for key, label, color, style, _ in GAP_STYLES[2:]:
                y = np.linalg.norm(estimates[key], axis=1)-chord[lo+1:hi]
                a.plot(t[z], np.r_[0, y, 0]*1000, c=color, ls=style, label=label)
            a.scatter(t[[lo, hi]], [0, 0], s=30, fc="white", ec=INK, zorder=5)
            a.legend(ncols=4, loc="lower center", bbox_to_anchor=(.5, 1))
            delta = estimates["assisted"]-estimates["hermite"]
            for j, (name, color, ls) in enumerate([("径向", BLUE, "-"), ("切向", RED, "--"),
                                                   ("高程", GREEN, "-.")]):
                b.plot(t[z], np.r_[0, delta[:, j], 0]*1000, c=color, ls=ls, label=name)
            b.legend(ncols=3, loc="lower center", bbox_to_anchor=(.5, 1))
            for panel in (a, b):
                for edge in (lo, hi):
                    panel.axvline(t[edge], color=INK, lw=.7, ls="--")
                panel.axvspan(t[lo-SIDE], t[lo], fc=SKY, alpha=.22)
                panel.axvspan(t[hi], t[hi+SIDE], fc=SKY, alpha=.22)
                panel.set_xlim(t[lo-150], t[hi+150])
            lines(a, "", "相对直线斜距差 / mm")
            lines(b, "相对时间 / s", "姿态修正量 / mm")
    errors.legend(*axes[0].get_legend_handles_labels(), ncols=4, loc="outside upper center")
    save(fig, "gap_model")
    save(errors, "gap_range")


def gap_figures():
    with np.load(BUILD / "gap.npz") as d:
        peak = abs(d["full"]).max()
        save(panels(d, ["full", "linear1000", "spline1000", "assisted1000"],
                    ["完整位置", "直线插值", "三次样条", "姿态辅助"],
                    (2, 2), (6.22, 5.73), peak, -38, measured=True), "gap_image")
        keys = ["spline1000", "assisted1000", "spline2000", "assisted2000"]
        diff = {k: abs(abs(d[k])-abs(d["full"])) for k in keys}
        diff.update(x=d["x"], y=d["y"])
        fig = panels(diff, keys, ["三次样条，1 s", "姿态辅助，1 s", "三次样条，2 s", "姿态辅助，2 s"],
                     (2, 2), (6.22, 5.73), peak, -48, measured=True)
        fig.axes[-1].set_ylabel("相对幅度差 / dB")
        save(fig, "gap_difference")

    rows = np.genfromtxt(OUT / "gaps.csv", delimiter=",", names=True, dtype=None, encoding="utf-8")
    widths = np.unique(rows["gap_ms"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.22, 3.12))
    detail, axes = plt.subplots(2, 1, sharex=True, figsize=(6.22, 4))
    for key, label, color, style, marker in GAP_STYLES:
        m = rows[rows["method"] == key]
        trial = m[m["gap_ms"] == 1000]
        for ax, pair, col in [(a, axes[0], "range_mm"), (b, axes[1], "image_pct")]:
            y = [np.median(m[col][m["gap_ms"] == w]) for w in widths]
            for panel, xs, ys in [(ax, widths/1000, y), (pair, trial["start_s"]+2, trial[col])]:
                panel.plot(xs, ys, label=label, c=color, ls=style, marker=marker, ms=4.5, mfc="white")
    for ax, pair, name in zip((a, b), axes, ["斜距均方根误差 / mm", "幅度图误差 / %"]):
        ax.set_yscale("log")
        ax.set_xticks(widths/1000, ["0.25", "0.5", "1", "1.5", "2"])
        lines(ax, "位置缺口长度 / s", name)
        lines(pair, "", name)
    axes[1].set_xticks(np.arange(18, 47, 4))
    axes[1].set_xlabel("孔径中心时刻 / s")
    for f in (fig, detail):
        f.legend(*f.axes[0].get_legend_handles_labels(), ncols=4, loc="outside upper center")
    save(fig, "gap_length")
    save(detail, "gap_windows")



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


def airborne_figures():
    meta, d = read_radar()
    position_record(d, meta["pri"])
    gap_paths(d, meta["pri"])
    gap_figures()
    t, pos = survey_tracks(d["pos"], d["counts"], meta["pri"])
    fig, (a, b) = plt.subplots(2, 1, figsize=(6.22, 3.6), sharex=True)
    for key, name, c, ls in [("line", "匀速直线", PURPLE, "-."), ("1", "1 Hz", ORANGE, "--"),
                             ("2.5", "2.5 Hz", BLUE, "-")]:
        e = range_stats(pos[key], pos["full"], t)[0]*1000
        a.plot(t, e, label=name, c=c, ls=ls)
        if key != "line":
            b.plot(t, e, c=c, ls=ls)
    a.legend(ncols=3, loc="lower center", bbox_to_anchor=(.5, .99))
    lines(a, "", "斜距差 / mm")
    lines(b, "孔径时间 / s", "局部放大 / mm")
    save(fig, "measured_path")

    with np.load(BUILD / "airborne.npz") as d:
        peak = abs(d["full"]).max()
        save(panels(d, ["line", "full"], ["匀速直线", "同步位置"],
                    (1, 2), (6.22, 3.03), peak, -38, measured=True), "observed")
        save(panels(d, ["1", "2.5"], ["1 Hz 位置节点", "2.5 Hz 位置节点"],
                    (1, 2), (6.22, 3.03), peak, -38, measured=True), "airborne")
        save(panels(d, ["gate", "phase"], ["仅更新距离门", "仅更新相位"],
                    (1, 2), (6.22, 3.08), peak, -38, measured=True), "measured_channels")


def draw(solution):
    study_design()
    sensitivity()
    geometry()
    branches()
    aperture()
    alignment(solution)
    navigation(solution)
    point_figures()
    statistics()
    compensation()
    airborne_figures()


if __name__ == "__main__":
    setup()
    draw(solve())
