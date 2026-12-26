"""平台轨迹、斜距误差与船舶运动的对照实验。"""
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline, make_interp_spline
from scipy.signal import savgol_filter, correlate
from scipy.ndimage import gaussian_filter

from gnss import DATA
from sar import (C, K, TIME, backproject, compress, entropy, moving_image,
                 oversample, pulse_terms, simulate)

OUT = Path(__file__).resolve().parent / "results"
BUILD = OUT.parent / "build"
MIDDLE = 62
CENTER = np.array([0., -480., 150.])
METHODS = ["line", "spp", "smooth", "gps", "gal"]


def tracks(solution, middle):
    t = solution["t"] - solution["t"][0]
    ref = solution["gal"]
    up = ref.mean(axis=0)*[1., 1., 1/(1-6.69437999014e-3)]
    up /= np.linalg.norm(up)
    along = ref[-1]-ref[0]
    along -= up*(up @ along)
    along /= np.linalg.norm(along)
    axes = np.array([along, np.cross(up, along), up])
    paths = {}
    for name in METHODS[1:]:
        xyz = savgol_filter(solution["spp"], 11, 2, axis=0) if name == "smooth" else solution[name]
        p = CubicSpline(t, xyz)(TIME+middle)
        paths[name] = (p-p.mean(axis=0)) @ axes.T + CENTER
    # 各轨迹独立消除孔径内的常平移，保留速度和更高阶运动。
    slope = TIME @ paths["gps"]/(TIME @ TIME)
    paths["line"] = CENTER + TIME[:, None]*slope
    return paths


def range_stats(pos, ref):
    e = np.linalg.norm(pos, axis=1)-np.linalg.norm(ref, axis=1)
    residual = e - e.mean() - TIME*(TIME @ e)/(TIME @ TIME)
    return e, residual, abs(np.exp(1j*K*residual).mean())


def estimate_bow(rc, line, r0, dr, k, w, u):
    """只用图像左半部估计弦线的二次斜距改正量。"""
    x, y = np.meshgrid(np.arange(-100, 0, 4), np.arange(-90, 91, 3))
    responses = np.empty((len(line), x.size), np.complex64)
    for i, term in enumerate(pulse_terms(rc, line, x.ravel(), y.ravel(), r0, dr, k)):
        responses[i] = term
    shape = 4*u*(1-u)

    def score(a):
        phase = np.exp(1j*k*a[:, None]*shape)
        images = (w*phase).astype("c8") @ responses
        return np.array([entropy(im) for im in images])

    coarse = np.linspace(-0.5, 0.5, 201)
    cost = score(coarse)
    fine = coarse[cost.argmin()] + np.arange(-10, 11)*0.0005
    best = fine[score(fine).argmin()]
    return best*shape, coarse, cost


def sensitivity(rc, track, x, y, r0, dr, k, w, u, reference):
    """在实测回波的成像几何中注入正、负二次斜距误差，保持脉冲与权重不变。"""
    q = 4*u*(1-u)
    q = (q-q.mean())/q.std()
    rows = []
    for mm in (-20, -12, -8, -4, -2, -1, 0, 1, 2, 4, 8, 12, 20):
        e = q*mm/1000
        eta = abs(np.average(np.exp(1j*k*e), weights=w))
        im = backproject(rc, track, x, y[:, None], r0-e, dr, k, w) if mm else reference
        peak = 20*np.log10(abs(im).max()/abs(reference).max())
        rows.append([mm, eta, peak, entropy(im)])
    return np.array(rows)


def measured(data=DATA):
    with np.load(data / "estuary.npz") as d:
        pos = (d["tx"]+d["rx"])/2
        offset = np.array([-650., 2840., -(650**2+2840**2)/12742000])
        track = (pos-d["origin"]) @ d["axes"].T-offset
        t = d["t"]
        u = (t-t[0])/(t[-1]-t[0])
        line = track[0]+u[:, None]*(track[-1]-track[0])
        idx = np.array([0, len(t)//2, len(t)-1])
        curve = make_interp_spline(u[idx], track[idx], k=2)(u)
        r0 = np.linalg.norm(pos-d["srp"], axis=1)+d["gate"]*d["dr"]
        rc = oversample(d["rc"])
        w = np.hanning(len(t))*d["valid"]
        x, y = np.arange(-120, 121), np.arange(-100, 101)
        dr, k = d["dr"]/4, 4*np.pi*d["fc"]/C
        delta, grid, cost = estimate_bow(rc, line, r0, dr, k, w, u)
        out = dict(x=x, y=y, t=t-t.mean(), delta=delta, grid=grid, cost=cost)
        for name, p in (("chord", line), ("auto", line), ("curve", curve), ("full", track)):
            correction = delta if name == "auto" else 0
            out[name] = backproject(rc, p, x, y[:, None], r0-correction, dr, k, w)
            out[name+"_error"] = np.linalg.norm(p, axis=1)-np.linalg.norm(track, axis=1)+correction
        out["gate"] = backproject(rc, track, x, y[:, None], r0, dr, k, w, phase_pos=line)
        out["phase"] = backproject(rc, line, x, y[:, None], r0, dr, k, w, phase_pos=track)
        out["sensitivity"] = sensitivity(rc, track, x, y, r0, dr, k, w, u, out["full"])
    geo = np.load(data / "geo.npy")
    # 配准也避开右侧检验区域，另留 20 m 缓冲。
    a, b = [gaussian_filter(abs(im[:, x < -20]), 2) for im in (out["full"], geo)]
    cc = correlate(a-a.mean(), b-b.mean(), mode="same")
    shift = np.array(np.unravel_index(cc.argmax(), cc.shape))-np.array(cc.shape)//2
    out.update(geo=geo, shift=shift)
    return out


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
