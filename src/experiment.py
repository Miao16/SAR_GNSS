"""以 5 Hz Galileo 航迹合成回波，对比三种 2.5 Hz GPS 插值方法。"""
import numpy as np
from scipy.interpolate import CubicHermiteSpline, CubicSpline, interp1d
from scipy.signal import find_peaks

from .gnss import solve
from .sar import K, T, TIME, backproject, compress, oversample, simulate

MIDDLE = 62  # 第 16 个孔径，60–64 s
CENTER = np.array([0., -480., 150.])
PAIR = ((-0.25, 0., 1.), (0.25, 0., 1.))


def local_axes(ref):
    up = ref.mean(axis=0)*[1., 1., 1/(1-6.69437999014e-3)]
    up /= np.linalg.norm(up)
    along = ref[-1]-ref[0]
    along -= up*(up @ along)
    along /= np.linalg.norm(along)
    return np.array([along, np.cross(up, along), up])


def interpolants(solution, axes):
    t = solution["t"]-solution["t"][0]
    p = (solution["gps"]-solution["gps"].mean(axis=0)) @ axes.T
    v = solution["gps_v"] @ axes.T
    return {"linear": interp1d(t, p, axis=0), "spline": CubicSpline(t, p),
            "velocity": CubicHermiteSpline(t, p, v)}


def centered(path, middle):
    # 对齐孔径内的平均位置，只比较相对运动。
    p = path(TIME+middle)
    return p-p.mean(axis=0)+CENTER


def range_stats(pos, ref, time=TIME, k=K, weights=None):
    e = np.linalg.norm(pos, axis=1)-np.linalg.norm(ref, axis=1)
    t = time-time.mean()
    residual = e - e.mean() - t*(t @ e)/(t @ t)
    return residual, abs(np.average(np.exp(1j*k*residual), weights=weights))


def resolved(x, cut):
    """两峰位置误差均不超过 0.10 m，且弱峰比中点高至少 3 dB。"""
    peaks = find_peaks(cut)[0]
    if len(peaks) < 2:
        return False
    idx = peaks[np.argsort(cut[peaks])[-2:]]
    error = max(abs(np.sort(x[idx]) - [a for a, _, _ in PAIR]))
    dip = 20*np.log10(cut[idx].min()/max(cut[x == 0].item(), 1e-30))
    return error <= 0.10 and dip >= 3


def trajectories():
    ref, nodes = solve(), solve(stride=2)
    axes = local_axes(ref["gal"])
    gal = (ref["gal"]-ref["gal"].mean(axis=0)) @ axes.T
    reference = CubicSpline(ref["t"]-ref["t"][0], gal)
    return reference, interpolants(nodes, axes)


def compare():
    reference, paths = trajectories()
    x = np.arange(-1800, 1801)/100
    view = abs(x) <= 1.5
    images, residuals, profiles, hits = {}, {}, [], []
    for mid in range(T//2, 120, T):
        truth = centered(reference, mid)
        rc = oversample(compress(simulate(truth, PAIR, seed=mid)))
        ideal = abs(backproject(rc, truth, x, 0.))
        assert resolved(x, ideal)
        scale = ideal.max()
        cuts, valid = [], []
        for name, path in paths.items():
            pos = centered(path, mid)
            cut = abs(backproject(rc, pos, x, 0.))
            # 在完整剖面判断两峰，显示时才截取目标附近的 3 m。
            valid.append(resolved(x, cut))
            cuts.append(cut[view]/scale)
            if mid == MIDDLE:
                y = np.arange(-45, 46)/25
                images[name] = abs(backproject(rc, pos, x[view], y[:, None]))/scale
                residuals[name] = range_stats(pos, truth)[0]
        profiles.append(cuts)
        hits.append(valid)
    return images, residuals, np.array(profiles), np.array(hits)
