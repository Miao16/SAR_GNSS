"""用一组距离条带估计公共相位，在另一组条带上评价。"""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize

from experiment import scene_positions
from sar import C, backproject, contrast, entropy, fmcw_profiles, pulse_terms

N = 8000
BLOCK = 100
GRID = (np.arange(480)-239.5)/5
PENALTY = 0.002


def strips(x):
    # 每 16 m 分配两个宽 6 m 的条带，中间留出 2 m。
    u = (x+48) % 16
    return (1 <= u) & (u < 7), (9 <= u) & (u < 15)


def modes(n, order):
    t = (np.arange(n)+0.5)/n-0.5
    a = np.cos(np.pi*(t[:, None]+0.5)*np.arange(2, order+1))
    # 常相位不影响幅度，一次项主要移动图像。
    return a-a.mean(axis=0)-np.outer(t, (t @ a)/(t @ t))


def objective(phase, blocks):
    z = np.exp(1j*phase)
    image = z @ blocks
    power = abs(image)**2
    total = power.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("估计区无有效回波")
    p = power/total
    logp = np.log(np.maximum(p, 1e-30))
    h = -p @ logp
    grad = 2/total*(z*(blocks @ (image.conj()*(logp+h)))).imag
    return h+PENALTY*np.mean(phase**2), grad+2*PENALTY*phase/len(phase)


def estimate(blocks, stages=(8, 16, 32)):
    weights = np.zeros(stages[-1]-1)
    for order in stages:
        a = modes(len(blocks), order)

        def loss(c):
            value, g = objective(a @ c, blocks)
            return value, a.T @ g

        fit = minimize(loss, weights[:order-1], method="L-BFGS-B", jac=True,
                       options={"maxiter": 600, "ftol": 1e-9})
        if not fit.success:
            raise RuntimeError(fit.message)
        weights[:order-1] = fit.x
    return weights


def phase_images(rc, pos, x, r0, dr, k, w):
    train, _ = strips(x)
    xs, ys = x[train][::2], x[::2]
    blocks = np.zeros((N//BLOCK, len(ys), len(xs)), complex)
    for i, term in enumerate(pulse_terms(rc, pos, xs, ys[:, None], r0, dr, k)):
        blocks[i//BLOCK] += term*w[i]
    blocks = blocks.reshape(len(blocks), -1)
    single = estimate(blocks, (32,))
    staged = estimate(blocks)
    phase = modes(N, 32) @ np.stack([single, staged]).T

    # 子孔径近似只用于估计，成像时逐次扫频施加平滑相位。
    weight = w[:, None]*np.exp(1j*phase)
    base, once, final = np.zeros((3, len(x), len(x)), complex)
    for i, term in enumerate(pulse_terms(rc, pos, x, x[:, None], r0, dr, k)):
        base += term*w[i]
        once += term*weight[i, 0]
        final += term*weight[i, 1]
    return {"spline": base, "single": once, "focused": final}, phase


def metrics(img):
    power = np.sort((abs(img)**2).ravel())
    share = 100*power[-round(0.01*len(power)):].sum()/power.sum()
    return entropy(img), contrast(img), share, 20*np.log10(abs(img).max())


def half_energy(power):
    """包含至少一半能量的最短连续像素区间，右端不含。"""
    s = np.r_[0., np.cumsum(power)]
    if not np.isfinite(s[-1]) or s[-1] <= 0 or np.any(power < 0):
        raise ValueError("剖面能量无效")
    end = np.searchsorted(s, s[:-1]+s[-1]/2)
    start = np.argmin(np.where(end < len(s), end-np.arange(len(power)), len(s)))
    return start, end[start]


def cuts(images):
    # 只用校正前图像确定检验区内能量最大的列，所有方法共用该列。
    _, test = strips(GRID)
    col = ((abs(images["spline"])**2).sum(axis=0)*test).argmax()
    for key, image in images.items():
        power = abs(image[:, col])**2
        left, right = half_energy(power)
        yield [key, GRID[col], GRID[power.argmax()], (right-left)*0.2]


def measured_aperture(meta, radar, start):
    ix = np.arange(start, start+N)
    nodes = np.arange(0, 48001, 400)  # 2.5 Hz，末端节点为 48 s
    p = scene_positions(radar["pos"])
    line = np.column_stack([np.interp(ix, nodes, c) for c in p[nodes].T])
    spline = CubicSpline(nodes, p[nodes])(ix)
    rc, r0, dr = fmcw_profiles(radar["data"][start:start+N, 0], meta["fsample"], meta["bw"])
    k = 4*np.pi*meta["fc"]/C
    w = np.hanning(N)
    w /= w.sum()
    images, phase = phase_images(rc, spline, GRID, r0, dr, k, w)
    stats = []
    train, test = strips(GRID)
    for key, path in (("linear", line), ("spline", spline), ("record", p[ix])):
        if key != "spline":
            images[key] = backproject(rc, path, GRID, GRID[:, None], r0, dr, k, w)
        error = np.linalg.norm(path, axis=1)-np.linalg.norm(p[ix], axis=1)
        stats.append([key, 1000*np.sqrt(np.mean(error**2))])
    scores = [[area, name, *metrics(images[name][:, keep])]
              for area, keep in (("estimate", train), ("test", test))
              for name in ("linear", "spline", "record", "single", "focused")]
    return images, phase, stats, scores
