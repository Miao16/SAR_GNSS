"""用本次运行的中间量与 CSV 重绘报告图件。"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from matplotlib.patches import Rectangle

from autofocus import GRID
from experiment import (BUILD, CENTER, MIDDLE, OUT, centered, chord_departure, interpolants, local_axes,
                        range_stats, scatterers, two_points)
from gnss import solve
from prepare import read_radar
from sar import BW, C, K, TIME

FIG = Path(__file__).resolve().parent / "report/figures"
INK, ORANGE, SKY, GREEN = "#000000", "#E69F00", "#56B4E9", "#009E73"
YELLOW, BLUE, RED, PURPLE = "#F0E442", "#0072B2", "#D55E00", "#CC79A7"
AMPLITUDE = LinearSegmentedColormap.from_list(
    "amplitude", [(0, INK), (.44, BLUE), (.76, SKY), (1, YELLOW)])
CURVES = (("linear", "直线插值", ORANGE, "--"), ("spline", "三次样条", GREEN, "-."),
          ("velocity", "速度约束", BLUE, "-"))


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


def data(name):
    return np.genfromtxt(OUT/(name+".csv"), delimiter=",", names=True, dtype=None, encoding="utf-8")


def double_points():
    with np.load(BUILD/"double.npz") as z:
        fig, axes = plt.subplots(1, 3, figsize=(6.24, 2.25), sharex=True, sharey=True)
        for j, (a, (key, name, *_)) in enumerate(zip(axes, CURVES)):
            im = a.imshow(abs(z[key])**2, origin="lower", extent=(-1.505, 1.505, -1.82, 1.82),
                          cmap=AMPLITUDE, vmin=0, vmax=1, interpolation="nearest", aspect="auto")
            a.plot([-.25, .25], [1.44]*2, "v", color="white", ms=4)
            a.set(title=f"({chr(97+j)})  {name}", xlabel="沿航向 / m",
                  xlim=(-1.18, 1.18), xticks=(-1, 0, 1), yticks=(-1, 0, 1))
        axes[0].set_ylabel("横航向 / m")
        fig.colorbar(im, ax=axes, pad=.015, label="相对功率")
        save(fig, "double")


def design():
    fig, ax = plt.subplots(figsize=(6.2, 3.08))
    ax.set(xlim=(0, 100), ylim=(0, 53))
    ax.axis("off")

    def box(x, y, w, label, color=INK):
        ax.add_patch(Rectangle((x-w/2, y-3.6), w, 7.2, fill=False, edgecolor=color, lw=.85))
        ax.text(x, y, label, ha="center", va="center")

    def arrow(x, y, u, v):
        ax.annotate("", (u, v), (x, y), arrowprops=dict(arrowstyle="-|>", color=INK, lw=.8,
                                                         shrinkA=1, shrinkB=1))

    for y, label in [(50, "(a)  实测 GNSS 航迹与双点回波仿真"), (22, "(b)  同一航次的位置与实测雷达回波")]:
        ax.text(.8, y, label, va="center", fontsize=10.5)
    for y, first, second in [(42, "GPS 位置与速度", "三种插值航迹"),
                             (32, "Galileo 参考航迹", "双点仿真回波"),
                             (14, "等间隔位置", "插值航迹"),
                             (4, "实测差频信号", "复距离像")]:
        box(13, y, 24, first)
        box(41, y, 22, second, BLUE if y in (42, 14) else INK)
        arrow(25, y, 30, y)
        arrow(52, y, 58, y+(2.8 if y in (32, 4) else -2.8))
    for y in (37, 9):
        box(65, y, 14, "反投影")
        arrow(72, y, 77, y if y == 37 else 14)
    box(88, 37, 22, "双点分辨检验", GREEN)
    box(88, 14, 22, "初始图像")
    box(88, 4, 22, "残余相位校正", GREEN)
    arrow(88, 10.4, 88, 7.6)
    save(fig, "design")


def navigation(sol):
    fig, (a, b) = plt.subplots(2, 1, figsize=(6.22, 3.04))
    t = sol["t"]-sol["t"][0]
    a.plot(t, np.linalg.norm(sol["gps_v"], axis=1), color=BLUE, lw=1.)
    a.axvspan(60, 64, color=ORANGE, alpha=.35)
    a.set(xlim=(0, 120), xticks=np.arange(0, 121, 20), title="(a)  GNSS 航段的多普勒测速结果")
    lines(a, "相对时间 / s", "速率 / (m/s)")
    m, d = read_radar()
    t = (d["counts"]-d["counts"][0])*m["pri"]
    b.plot(t, d["pos"][:, 2], color=BLUE)
    for j in range(6):
        if j % 2 == 0:
            b.axvspan(8*j, 8*j+8, color=SKY, alpha=.18)
    b.set(xlim=(0, 48), xticks=np.arange(0, 49, 8), title="(b)  实测雷达航段的高度变化与孔径划分")
    b.ticklabel_format(useOffset=False)
    lines(b, "相对时间 / s", "高度 / m")
    save(fig, "flight")


def between_nodes(sol, methods):
    t = sol["t"]-sol["t"][0]
    seg = t[[312, 314]]  # 约 62.4 至 62.8 s
    tt = np.linspace(*seg, 151)
    line = methods["linear"](tt)
    los = CENTER/np.linalg.norm(CENTER)
    v = methods["velocity"](seg, 1) @ los
    u = np.diff(methods["velocity"](seg) @ los)/np.diff(seg)
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.23, 2.68))
    for ax in (a, b):
        for key, label, color, style in CURVES:
            f = methods[key]
            y = (f(tt)-line) @ los
            if ax is b:
                y = f(tt, 1) @ los-u if key != "linear" else np.zeros_like(tt)
            ax.plot(tt-seg[0], 1000*y, style, color=color, label=label, lw=1.65)
        ax.set(xticks=[0, .1, .2, .3, .4], xlim=(-.01, .41))
    a.scatter(seg-seg[0], np.zeros(2), color=INK, s=17, zorder=5)
    b.scatter(seg-seg[0], (v-u)*1000, s=20, color=BLUE, zorder=5, clip_on=False)
    lines(a, "节点后时间 / s", "相对位移 / mm")
    lines(b, "节点后时间 / s", "相对速度 / (mm/s)")
    a.set_title("(a)  相对两端连线的位移")
    b.set_title("(b)  相对区间平均值的速度")
    fig.legend(*a.get_legend_handles_labels(), loc="outside lower center", ncols=3)
    save(fig, "segment")


def midpoint():
    d = data("midpoint")
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.25, 2.74))
    pick = (d["time_s"] > 60) & (d["time_s"] < 64)
    t = d["time_s"][pick]
    for key, name, col, style in CURVES:
        y = d[key+"_mm"]
        a.plot(t, y[pick], style, marker="o", ms=3.8, mfc="white", color=col, label=name)
        b.plot(np.sort(abs(y-d["gal_mm"])), 100*(np.arange(len(d))+1)/len(d),
               style, color=col, label=name)
    a.plot(t, d["gal_mm"][pick], "x", ms=5, color=INK, label="Galileo", zorder=5)
    a.set(xticks=np.arange(60, 65), title="(a)  孔径内的 10 个中点", xlim=(60, 64))
    b.set(ylim=(0, 102), xlim=(0, 28), title="(b)  全航段的 300 个中点")
    lines(a, "相对时间 / s", "偏离两端连线的位移 / mm")
    lines(b, "位移差绝对值 / mm", "累计比例 / %")
    fig.legend(*a.get_legend_handles_labels(), loc="outside lower center", ncols=4)
    save(fig, "midpoint")


def phasors(sol, paths, axes):
    ideal = centered(interpolants(sol, axes, "gal")["spline"], MIDDLE)
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.23, 2.78))
    for key, name, col, style in CURVES:
        _, residual, eta = range_stats(centered(paths[key], MIDDLE), ideal)
        a.plot(TIME+MIDDLE, residual*1e3, style, lw=1.4, color=col, label=name)
        z = np.r_[0, np.exp(1j*K*residual).cumsum()]/len(TIME)
        b.plot(z.real, z.imag, style, color=col)
        b.scatter(z.real[-1], z.imag[-1], c=col, s=15)
        dy = .04 if key == "velocity" else -.09
        b.text(z.real[-1], z.imag[-1]+dy, f"{eta:.2f}", ha="center", color=INK)
    a.set(xticks=range(60, 65), xlim=(60, 64), title="(a)  去除常量与线性项后的斜距差")
    b.axhline(0, color=INK, lw=.6, zorder=-1)
    b.set(xlim=(-.04, 1.03), ylim=(-.33, .35), aspect="equal", title="(b)  单位相量的累加轨迹")
    lines(a, "相对时间 / s", "斜距残差 / mm")
    lines(b, "实部", "虚部")
    a.legend(loc="best", fontsize=8.6)
    save(fig, "phasors")

def double_profiles():
    with np.load(BUILD/"profiles.npz") as d:
        x = d["x"]
        profiles = d["profiles"].reshape(-1, 3, len(x))
    rows = data("targets")
    valid = rows[(rows["reference"] == "spline") & (rows["hz"] == 2.5)]["resolved"].reshape(-1, 3)
    fig, axes = plt.subplots(1, 3, figsize=(6.25, 3.61), sharey=True)
    for i, (a, (_, name, *_)) in enumerate(zip(axes, CURVES)):
        image = a.imshow(db(profiles[:, i], 1.), extent=(-1.505, 1.505, 30.5, .5), aspect="auto",
                         cmap=AMPLITUDE, vmin=-22, vmax=0, interpolation="nearest")
        missed = 1+np.flatnonzero(~valid[:, i].astype(bool))
        a.scatter(np.full(len(missed), 1.38), missed, color=RED, s=10, marker="x", lw=.85, zorder=3)
        a.scatter([-.25, .25], [0., 0.], marker="v", color=INK, s=13, clip_on=False)
        a.set(title=f"({chr(97+i)})  {name}", xlabel="沿航向 / m", xticks=(-1, 0, 1),
              yticks=[1, 5, 10, 15, 20, 25, 30], xlim=(-1.23, 1.52), ylim=(30.5, -1.0))
        a.axvspan(1.23, 1.52, color="white")
    axes[0].set_ylabel("孔径序号")
    fig.colorbar(image, ax=axes, ticks=(-20, -15, -10, -5, 0), pad=.02, label="相对幅度 / dB")
    save(fig, "profiles")

    fig, axes = plt.subplots(1, 2, figsize=(6.25, 2.84), sharey=True)
    for ax, j in zip(axes, (15, 29)):
        for loc in (-.25, .25):
            ax.axvline(loc, c=INK, alpha=.7, ls=":", lw=.85)
        for cut, (_, name, col, style) in zip(profiles[j], CURVES):
            ax.plot(x, cut, style, color=col, label=name)
        ax.set(xticks=(-1, -.5, 0, .5, 1), xlim=(-1, 1), ylim=(0, 1.09))
        lines(ax, "沿航向 / m", "")
    axes[0].set(title="(a)  第 16 个孔径", ylabel="相对幅度")
    axes[1].set_title("(b)  第 30 个孔径")
    axes[1].legend(loc="upper right", fontsize=8.3, handlelength=1.55)
    save(fig, "cuts")


def time_scale():
    fig, ax = plt.subplots(figsize=(6.18, 1.95))
    ax.set(xlim=(-.22, 1.27), ylim=(-.35, 2.7))
    ax.axis("off")
    for y, xs, label, col in [(2.18, np.arange(4)*.4, "GPS 位置与速度", BLUE),
                               (1.17, np.arange(7)*.2, "Galileo 位置", INK),
                               (.16, (np.arange(307)+.5)/256, "雷达脉冲", GREEN)]:
        ax.text(-.022, y, label, ha="right", va="center", color=col)
        ax.hlines(y, 0, 1.2, color=INK, lw=.6)
        if label == "雷达脉冲":
            ax.vlines(xs, -.04, .36, color=col, lw=.43)
        else:
            ax.plot(xs, np.full_like(xs, y), "o", ms=5.1, color=col)
    for i in range(7):
        x = i*.2
        ax.plot([x]*2, [.37, 2.13 if i % 2 == 0 else 1.12], color=INK, alpha=.47, ls=":", lw=.8)
        if i % 2:
            ax.plot(x, 1.17, "o", mfc=ORANGE, mec=ORANGE, ms=5.4)
        else:
            ax.text(x, 2.44, f"{x:.1f} s", ha="center")
    ax.text(.6, 1.48, "中间历元", color=RED, ha="center")
    save(fig, "time_scale")


def prediction():
    d = data("positions")
    pos = np.column_stack([d[k] for k in ("x_m", "y_m", "z_m")])
    vel = np.column_stack([d[k] for k in ("vx_ms", "vy_ms", "vz_ms")])
    expected = 1000*chord_departure(d["gps_s"], pos, vel)
    observed = data("midpoint")["gal_mm"]
    q, actual = np.sqrt(np.mean(np.array([expected, observed]).reshape(2, -1, 10)**2, axis=2))
    scores = data("targets")
    rows = scores[(scores["reference"] == "spline") & (scores["hz"] == 2.5)
                  & (scores["method"] == "linear")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.25, 2.66), sharex=True)
    a.plot([3, 19], [3, 19], ":", color=INK, lw=.8)
    a.scatter(q, actual, color=BLUE, s=15)
    for ok, c, mark, label in [(1, BLUE, "o", "已分辨"), (0, RED, "x", "未分辨")]:
        keep = rows["resolved"] == ok
        b.scatter(q[keep], rows["residual_mm"][keep], color=c, marker=mark, label=label, s=19)
    a.set(title="(a)  Galileo 中点检验", aspect="auto")
    b.set_title("(b)  直线插值的成像结果")
    b.legend(loc="upper left", fontsize=8.5, handletextpad=.18)
    for ax, ylabel in [(a, "实测偏离量均方根 / mm"), (b, "斜距残差均方根 / mm")]:
        ax.set(xticks=[4, 8, 12, 16], xlim=(3, 19))
        lines(ax, "GPS 预计偏离量均方根 / mm", ylabel)
    save(fig, "prediction")


def gnss_figures(sol):
    axes = local_axes(sol["gal"])
    paths = interpolants(solve(stride=2), axes)
    double_points()
    design()
    geometry()
    aperture()
    sensitivity()
    between_nodes(sol, paths)
    navigation(sol)
    time_scale()
    midpoint()
    phasors(sol, paths, axes)
    double_profiles()
    prediction()


def spatial_split():
    fig, ax = plt.subplots(figsize=(6.22, 2.02))
    ax.set(xlim=(-.25, 16.25), ylim=(-.4, 5.5))
    ax.axis("off")
    colors = (BLUE, ORANGE)
    for j in range(6):
        for i, color in enumerate(colors):
            x = (16*j+1+8*i)/6
            ax.add_patch(Rectangle((x, .48), 1, 1.21, fc=color, alpha=.85))
        ax.text((16*j+8)/6, .17, f"{16*j-40} m", ha="center", va="center")
    for j in range(7):
        ax.plot([16*j/6]*2, [.45, 1.73], lw=.6, c=INK)
    for x, label, color in zip((1, 9), ("估计区", "检验区"), colors):
        ax.add_patch(Rectangle((x, 3.45), 6, 1.08, fc=color, alpha=.27, ec=color))
        ax.text(x+3, 3.98, label+"  6 m", va="center", ha="center")
    ax.text(8, 3.98, "2 m", va="center", ha="center")
    for x in (0, 16):
        ax.plot([x]*2, [3.4, 4.6], c=INK, lw=.8)
        ax.plot([x, (32+x)/6], [3.4, 1.75], color=INK, ls=":", lw=.8)
    ax.text(8, 5.08, "一个 16 m 区间内的条带分配", ha="center")
    ax.text(8, 2.40, "地面径向各区间中心坐标", ha="center")
    save(fig, "strips")


def real_images():
    fig, axes = plt.subplots(2, 3, figsize=(6.26, 4.12), sharex=True, sharey=True)
    keys = ("spline", "record", "focused")
    for j, label in enumerate(("三次样条", "逐扫频位置", "样条与自聚焦")):
        axes[0, j].set_title(f"({chr(97+j)})  {label}")
        axes[1, j].set_xlabel("地面径向 / m")
    for t, row in zip((0, 40), axes):
        with np.load(BUILD/f"image{t}.npz") as z:
            ref = max(abs(z[k]).max() for k in keys)
            for key, a in zip(keys, row):
                im = a.imshow(db(z[key], ref), origin="lower", extent=(-48, 48, -48, 48),
                              vmin=-42, vmax=0, cmap=AMPLITUDE, interpolation="nearest")
                a.set(xticks=(-32, 0, 32), yticks=(-32, 0, 32))
            row[0].set_ylabel(f"{t}–{t+8} s\n切向 / m")
    fig.colorbar(im, ax=axes, pad=.016, label="相对幅度 / dB")
    save(fig, "focus")

    with np.load(BUILD/"image40.npz") as z:
        x = (GRID >= -17) & (GRID < 17)
        y = (GRID >= -27) & (GRID < 7)
        region = {k: z[k][np.ix_(y, x)] for k in ("spline", "focused")}
        ref = max(abs(a).max() for a in region.values())
        region.update(x=GRID[x], y=GRID[y])
        fig = panels(region, ("spline", "focused"), ("三次样条", "样条与自聚焦"),
                     (1, 2), (6.23, 3.19), ref, -32, measured=True)
        save(fig, "detail")


def column_plots():
    result = data("widths")
    fig, axes = plt.subplots(1, 2, figsize=(6.27, 2.87))
    for i, (ax, t) in enumerate(zip(axes, (0, 40))):
        rows = result[result["start_s"] == t]
        x = rows["radial_m"][0]
        col = abs(GRID-x).argmin()
        with np.load(BUILD/f"image{t}.npz") as z:
            for k, name, c, ls in [("spline", "三次样条", ORANGE, "--"),
                                    ("focused", "样条与自聚焦", BLUE, "-")]:
                p = abs(z[k][:, col])**2
                width = rows[rows["method"] == k]["width_m"][0]
                ax.plot(GRID, p*100/p.sum(), ls, c=c, label=f"{name}  {width:.1f} m")
        ax.set(xlim=(4, 25) if i == 0 else (14, 36), ylim=(0, 8.8 if i == 0 else 19),
               title=f"({chr(97+i)})  {t}–{t+8} s，径向坐标 {x:g} m")
        ax.legend(loc="upper right", fontsize=8.6)
        lines(ax, "切向坐标 / m", "" if i else "像素能量占全列比例 / %")
    save(fig, "columns")


def paired_results():
    q = data("quality")
    q = q[q["region"] == "test"]
    widths = data("widths")
    fig, axes = plt.subplots(1, 2, figsize=(6.24, 2.76))
    for ax, d, col, label, title in [
            (axes[0], q, "share_pct", "能量占比 / %", "(a)  检验区最亮的 1% 像素"),
            (axes[1], widths, "width_m", "宽度 / m", "(b)  固定剖面上的半能量宽度")]:
        for k, name, c, ls, marker in [("spline", "三次样条", ORANGE, "--", "s"),
                                       ("record", "逐扫频位置", INK, ":", "+"),
                                       ("focused", "样条与自聚焦", BLUE, "-", "o")]:
            y = d[d["method"] == k]
            ax.plot(y["start_s"], y[col], ls, c=c, marker=marker,
                    ms=5, mfc="white", label=name, clip_on=False)
        ax.set(xticks=np.arange(0, 48, 8), title=title)
        lines(ax, "孔径起始时间 / s", label)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    save(fig, "changes")


def radar_figures():
    spatial_split()
    real_images()
    column_plots()
    paired_results()


def draw(sol):
    gnss_figures(sol)
    radar_figures()


if __name__ == "__main__":
    setup()
    draw(solve())
