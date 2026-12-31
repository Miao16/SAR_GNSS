"""在相同坐标与色标下比较聚焦结果。"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

from .autofocus import GRID, cuts
from .experiment import MIDDLE
from .sar import TIME

OUT = Path(__file__).resolve().parents[1] / "figures"
COLORS = LinearSegmentedColormap.from_list(
    "power", [(0, "#000000"), (.44, "#0072B2"), (.76, "#56B4E9"), (1, "#F0E442")])
STYLES = {
    "linear": ("直线插值", "#E69F00", "--"),
    "spline": ("三次样条", "#009E73", "-."),
    "velocity": ("多普勒速度约束", "#0072B2", "-"),
    "focused": ("样条与自聚焦", "#0072B2", "-"),
}


def setup():
    if not any(f.name == "SimSun" for f in font_manager.fontManager.ttflist):
        for path in font_manager.findSystemFonts():
            if Path(path).name.lower() == "simsun.ttc":
                font_manager.fontManager.addfont(path)
    fonts = ["Times New Roman", "SimSun"]
    for font in fonts:
        font_manager.findfont(font, fallback_to_default=False)
    plt.rcParams.update({
        "font.family": fonts, "font.size": 11, "axes.titlesize": 12,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .7,
        "lines.linewidth": 1.6, "legend.frameon": False, "legend.fontsize": 10,
        "figure.constrained_layout.use": True, "pdf.fonttype": 42, "savefig.dpi": 300,
    })
    OUT.mkdir(exist_ok=True)


def save(fig, name):
    fig.savefig(OUT / f"{name}.png")
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)
    print(f"figures/{name}.png")


def focus(images, residuals):
    fig = plt.figure(figsize=(8.4, 5.65))
    top, bottom = fig.subfigures(2, 1)
    axes = top.subplots(1, 3, sharex=True, sharey=True)
    a, b = bottom.subplots(1, 2)
    for ax, (key, image) in zip(axes, images.items()):
        label, color, style = STYLES[key]
        im = ax.imshow(image**2, origin="lower", extent=(-1.505, 1.505, -1.82, 1.82),
                       vmin=0, vmax=1, cmap=COLORS, aspect="auto", interpolation="nearest")
        ax.plot([-.25, .25], [1.45, 1.45], "v", color="white", ms=5)
        ax.set(title=label, xlabel="沿航向 / m", xlim=(-1.2, 1.2), xticks=(-1, 0, 1), yticks=(-1, 0, 1))
        a.plot(TIME+MIDDLE, residuals[key]*1000, style, color=color, label=label)
        b.plot(np.linspace(-1.5, 1.5, image.shape[1]), image[len(image)//2], style, color=color)
    axes[0].set_ylabel("横航向 / m")
    top.colorbar(im, ax=axes, pad=.015, label="相对功率")
    a.set(xlabel="相对时间 / s", ylabel="斜距残差 / mm", xlim=(MIDDLE-2, MIDDLE+2))
    b.set(xlabel="沿航向 / m", ylabel="相对幅度", xlim=(-1, 1), ylim=(0, 1.05))
    for target in (-.25, .25):
        b.axvline(target, color="black", lw=.9, ls=":")
    for ax in (a, b):
        ax.grid(alpha=.15)
    bottom.legend(*a.get_legend_handles_labels(), loc="outside lower center", ncols=3)
    save(fig, "focus")


def resolution(profiles, hits):
    n = len(profiles)
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 4.3), sharex=True, sharey=True)
    for i, (ax, key) in enumerate(zip(axes, ("linear", "spline", "velocity"))):
        db = 20*np.log10(np.maximum(profiles[:, i], 1e-6))
        im = ax.imshow(db, extent=(-1.505, 1.505, n+.5, .5), cmap=COLORS, aspect="auto",
                       vmin=-22, vmax=0, interpolation="nearest")
        ax.axvspan(1.23, 1.52, color="white")
        missed = 1+np.flatnonzero(~hits[:, i])
        ax.scatter(np.full(len(missed), 1.38), missed, c="#D55E00", marker="x", s=14, lw=1, label="未分辨")
        ax.scatter([-.25, .25], [0, 0], c="black", marker="v", s=15, label="目标位置")
        ax.set(title=f"{STYLES[key][0]}  分辨 {hits[:, i].sum()}/{n}", xlabel="沿航向 / m",
               xlim=(-1.23, 1.52), ylim=(n+.5, -1), yticks=[1, 5, 10, 15, 20, 25, 30])
    axes[0].set_ylabel("合成孔径序号")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    fig.colorbar(im, ax=axes, pad=.012, label="相对幅度 / dB", ticks=(-20, -15, -10, -5, 0))
    save(fig, "resolution")


def measured(images):
    fig = plt.figure(figsize=(8.4, 5.65))
    top, bottom = fig.subfigures(2, 1, height_ratios=(1.25, 1))
    axes = top.subplots(1, 3, sharex=True, sharey=True)
    profile = bottom.subplots()
    ref = max(abs(image).max() for image in images.values())
    for ax, (key, x, power, width) in zip(axes, cuts(images)):
        label, color, style = STYLES[key]
        db = 20*np.log10(np.maximum(abs(images[key])/ref, 1e-6))
        im = ax.imshow(db, origin="lower", extent=(-48, 48, -48, 48),
                       vmin=-42, vmax=0, cmap=COLORS, interpolation="nearest")
        ax.axvline(x, color="white", lw=.7, ls=":")
        ax.set(title=label, xlabel="地面径向 / m", xticks=(-32, 0, 32), yticks=(-32, 0, 32))
        profile.plot(GRID, 100*power, style, color=color, label=f"{label}  {width:.1f} m")
    axes[0].set_ylabel("地面切向 / m")
    top.colorbar(im, ax=axes, pad=.015, label="相对幅度 / dB")
    profile.set(xlabel="地面切向 / m", ylabel="剖面能量占比 / %", xlim=(12, 38), ylim=(0, None))
    profile.grid(alpha=.15)
    profile.legend(title="半能量宽度", loc="upper right")
    save(fig, "measured")
