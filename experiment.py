"""平台轨迹、斜距误差与船舶运动的对照实验。"""
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicHermiteSpline, CubicSpline, interp1d
from scipy.signal import savgol_filter

from gap import BEFORE, gap_trials
from sar import (C, DR, K, R0, TIME, backproject, compress, entropy, fmcw_profiles, moving_image,
                 oversample, simulate)

OUT = Path(__file__).resolve().parent / "results"
BUILD = OUT.parent / "build"
SWEEPS = 4000
MIDDLE = 62
CENTER = np.array([0., -480., 150.])
PAIR = ((-0.25, 0., 1.), (0.25, 0., 1.))
METHODS = ["line", "spp", "smooth", "gps", "gal"]


def local_axes(ref):
    up = ref.mean(axis=0)*[1., 1., 1/(1-6.69437999014e-3)]
    up /= np.linalg.norm(up)
    along = ref[-1]-ref[0]
    along -= up*(up @ along)
    along /= np.linalg.norm(along)
    return np.array([along, np.cross(up, along), up])


def interpolants(solution, axes, key="gps"):
    t = solution["t"]-solution["t"][0]
    p = (solution[key]-solution[key].mean(axis=0)) @ axes.T
    v = solution[key+"_v"] @ axes.T
    return {"linear": interp1d(t, p, axis=0), "spline": CubicSpline(t, p),
            "velocity": CubicHermiteSpline(t, p, v)}


def centered(path, middle):
    p = path(TIME+middle)
    return p-p.mean(axis=0)+CENTER


def chord_departure(t, pos, velocity):
    """由两端测速预测区间中点偏离连线的视线分量，单位为米。"""
    los = (CENTER/np.linalg.norm(CENTER)) @ local_axes(pos)
    return -np.diff(t)*np.diff(velocity @ los)/8


def tracks(solution, middle):
    t = solution["t"] - solution["t"][0]
    axes = local_axes(solution["gal"])
    paths = {}
    for name in METHODS[1:]:
        xyz = savgol_filter(solution["spp"], 11, 2, axis=0) if name == "smooth" else solution[name]
        p = CubicSpline(t, xyz)(TIME+middle)
        paths[name] = (p-p.mean(axis=0)) @ axes.T + CENTER
    # 各轨迹独立消除孔径内的常平移，保留速度和更高阶运动。
    slope = TIME @ paths["gps"]/(TIME @ TIME)
    paths["line"] = CENTER + TIME[:, None]*slope
    return paths


def range_stats(pos, ref, time=TIME, k=K, weights=None):
    e = np.linalg.norm(pos, axis=1)-np.linalg.norm(ref, axis=1)
    t = time-time.mean()
    residual = e - e.mean() - t*(t @ e)/(t @ t)
    return e, residual, abs(np.average(np.exp(1j*k*residual), weights=weights))


def scene_positions(pos):
    center = np.array([970., -636., 0.])
    u = center/np.linalg.norm(center)
    axes = np.array([u, [-u[1], u[0], 0], [0., 0., 1.]])
    origin = [*pos[:SWEEPS, :2].astype(float).mean(0), 0.]
    return (pos-origin-center) @ axes.T


def survey_tracks(pos, counts, pri, start=0):
    """同一地面网格用于全航段。以第一段测线的平均水平位置确定场景中心。"""
    idx = slice(start, start+SWEEPS+1)
    if (len(pos) != len(counts) or len(counts[idx]) != SWEEPS+1
            or not np.all(np.diff(counts[idx]) == 1)):
        raise ValueError("扫频时刻与位置节点不一致")
    t = (counts[idx]-counts[start])*pri
    p = scene_positions(pos)[idx]
    # 末端节点只用于插值，回波窗口左闭右开。
    full = p[:-1]
    dt = t[:-1]-t[:-1].mean()
    line = full.mean(0)+dt[:, None]*(dt @ full)/(dt @ dt)
    paths = {"line": line}
    for hz in (0.5, 1, 2.5, 5):
        step = round(1/(hz*pri))
        paths[str(hz)] = CubicSpline(t[::step], p[::step])(t[:-1])
    paths["full"] = full
    return t[:-1], paths


def yaw_offset(pos, yaw, lever):
    """假设杆臂在孔径中心沿切向，仅注入实测航向变化引起的水平位移。"""
    angle = yaw.astype(float)-yaw[len(yaw)//2]
    trial = pos.copy()
    trial[:, 0] -= lever*np.sin(angle)
    trial[:, 1] += lever*(np.cos(angle)-1)
    return trial


def measured(meta, radar, start, coeff):
    t, paths = survey_tracks(radar["pos"], radar["counts"], meta["pri"], start)
    span = slice(start, start+SWEEPS)
    rc, r0, dr = fmcw_profiles(radar["data"][span, 0], meta["fsample"], meta["bw"])
    k = 4*np.pi*meta["fc"]/C
    x, y = np.arange(-240, 241)/5, np.arange(-120, 121)*0.4
    w = np.hanning(len(t))
    yaw = radar["att"][span, 2].astype(float)
    # 杆臂为人为设定，原数据没有给出安装标定值。
    for name, length in (("minus", -0.30), ("plus", 0.30)):
        paths[name] = yaw_offset(paths["full"], yaw, length)
    images = {}
    stats = []
    for name, pos in paths.items():
        _, residual, eta = range_stats(pos, paths["full"], t, k, w)
        stats.append((name, 1000*residual.std(), eta))
        images[name] = backproject(rc, pos, x, y[:, None], r0, dr, k, w)
    for name, gate, phase in [("gate", "full", "line"), ("phase", "line", "full")]:
        images[name] = backproject(rc, paths[gate], x, y[:, None], r0, dr, k, w, phase_pos=paths[phase])

    def focus(span, position, phase_pos=None):
        weight = w[span]
        partial = backproject(rc[span], position, x, y[:, None], r0, dr, k, weight, phase_pos=phase_pos)
        return partial*(weight.sum()/w.sum())

    gaps, examples = [], {}
    if start >= BEFORE:
        gaps, examples = gap_trials(paths["full"], radar["att"][span], meta["pri"],
                                    coeff, focus, images["full"])
    return x, y, images, stats, gaps, examples


def two_points():
    """等距双点共用回波，只改相干积累时间。"""
    pos = np.tile(CENTER, (len(TIME), 1))
    pos[:, 0] = 18*TIME
    rc = oversample(compress(simulate(pos, PAIR)))
    x = np.arange(-150, 151)/100
    short = abs(TIME) < 0.5
    return (R0 + np.arange(rc.shape[1])*DR/4, abs(rc[len(TIME)//2]), x,
            abs(backproject(rc[short], pos[short], x, 0.)), abs(backproject(rc, pos, x, 0.)))


def point_case(sol, middle):
    p = tracks(sol, middle)
    raw = simulate(p["gal"], [(0, 0, 1)], seed=middle)
    rc = oversample(compress(raw))
    # 用整厘米生成网格，让 ±0.4 m 两个端点都计入原位功率。
    x = np.arange(-1800, 1801)/100
    cuts = {key: abs(backproject(rc, p[key], x, 0.)) for key in METHODS}
    rows = []
    for key in METHODS:
        _, residual, eta = range_stats(p[key], p["gal"])
        cut = cuts[key]
        ratio = 20*np.log10(cut.max()/cuts["gal"].max())
        frac = (cut[abs(x) <= 0.4]**2).sum()/(cut**2).sum()
        rows.append([middle, key, 1000*residual.std(), eta, ratio, x[cut.argmax()], frac])
    return rows, cuts, rc, x, p, raw


def point_maps(rc, p):
    x, y = np.linspace(-12, 12, 481), np.linspace(-3, 3, 61)
    maps = {m: backproject(rc, p[m], x, y[:, None]) for m in METHODS}
    return dict(maps, x=x, y=y)


def error_shapes(rc, pos, x):
    # 相同均方根的径向扰动，分离常量、斜率和非线性项。
    unit = pos/np.linalg.norm(pos, axis=1)[:, None]
    shapes = dict(constant=np.ones_like(TIME), slope=TIME,
                  quadratic=TIME**2-np.mean(TIME**2), wave=np.sin(2*np.pi*TIME))
    out = {}
    for key, f in shapes.items():
        e = 0.02*f/np.sqrt(np.mean(f**2))
        out[key] = abs(backproject(rc, pos+e[:, None]*unit, x, 0.))
        out[key+"_error"] = e
    return out


def scatterers():
    pts = [(x, s*w, 0.8) for x, w in [(-10, 2.1), (-7, 2.3), (-4, 2.3), (-1, 2.3),
                                       (2, 2.3), (5, 2.2), (8, 1.4)] for s in (-1, 1)]
    pts += [(10, 0, 1.2), (-10, 0, 0.8), (-6, 0, 1.6), (-4, 0.8, 1.3),
            (-4, -0.8, 1.3), (1, 0, 1.0), (5, 0, 0.9)]
    phases = np.random.default_rng(7).uniform(-np.pi, np.pi, len(pts))
    return [(x, y, a*np.exp(1j*ph)) for (x, y, a), ph in zip(pts, phases)]


def estimate_speed(rc, pos):
    x, y = np.linspace(-14, 14, 225), np.linspace(-4, 4, 17)[:, None]

    def scores(speeds):
        return np.array([entropy(moving_image(rc, pos, x, y, v)) for v in speeds])

    coarse = np.linspace(0., 5., 21)
    cost = scores(coarse)
    fine = coarse[cost.argmin()]+np.arange(-10, 11)*0.025
    fine = fine[(fine >= 0) & (fine <= 5)]
    fine_cost = scores(fine)
    return fine[fine_cost.argmin()], coarse, cost, fine, fine_cost


def boat_case(sol, middle, truth=2.73):
    p = tracks(sol, middle)
    raw = simulate(p["gal"], scatterers(), truth, seed=middle+100)
    rc = oversample(compress(raw))
    v, coarse, cost, fine, fine_cost = estimate_speed(rc, p["gps"])
    x, y = np.linspace(-18, 18, 451), np.linspace(-5, 5, 81)
    out = dict(x=x, y=y, speed=v, truth=truth, coarse=coarse, cost=cost, fine=fine, fine_cost=fine_cost)
    for key, track, speed in [("static", "gps", 0), ("estimated", "gps", v),
                              ("known", "gps", truth), ("reference", "gal", truth)]:
        out[key] = moving_image(rc, p[track], x, y[:, None], speed)
    return out
