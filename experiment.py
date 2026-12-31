"""航迹插值与斜距误差。"""
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicHermiteSpline, CubicSpline, interp1d

from sar import DR, K, R0, TIME, backproject, compress, oversample, simulate

OUT = Path(__file__).resolve().parent / "results"
BUILD = OUT.parent / "build"
MIDDLE = 62
CENTER = np.array([0., -480., 150.])
PAIR = ((-0.25, 0., 1.), (0.25, 0., 1.))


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
    # 对齐孔径内的平均位置，只比较相对运动。
    p = path(TIME+middle)
    return p-p.mean(axis=0)+CENTER


def chord_departure(t, pos, velocity):
    """由两端测速预测区间中点偏离连线的视线分量，单位为米。"""
    los = (CENTER/np.linalg.norm(CENTER)) @ local_axes(pos)
    return -np.diff(t)*np.diff(velocity @ los)/8


def range_stats(pos, ref, time=TIME, k=K, weights=None):
    e = np.linalg.norm(pos, axis=1)-np.linalg.norm(ref, axis=1)
    t = time-time.mean()
    residual = e - e.mean() - t*(t @ e)/(t @ t)
    return residual, abs(np.average(np.exp(1j*k*residual), weights=weights))


def scene_positions(pos):
    center = np.array([970., -636., 0.])
    u = center/np.linalg.norm(center)
    axes = np.array([u, [-u[1], u[0], 0], [0., 0., 1.]])
    origin = [*pos[:4000, :2].astype(float).mean(0), 0.]
    return (pos-origin-center) @ axes.T


def two_points():
    """等距双点共用回波，只改相干积累时间。"""
    pos = np.tile(CENTER, (len(TIME), 1))
    pos[:, 0] = 18*TIME
    rc = oversample(compress(simulate(pos, PAIR)))
    x = np.arange(-150, 151)/100
    short = abs(TIME) < 0.5
    return (R0 + np.arange(rc.shape[1])*DR/4, abs(rc[len(TIME)//2]), x,
            abs(backproject(rc[short], pos[short], x, 0.)), abs(backproject(rc, pos, x, 0.)))
