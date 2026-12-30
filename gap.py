"""只遮蔽位置。端点、段外位置和同步姿态始终可用。"""
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import CubicHermiteSpline, CubicSpline

LENGTHS = (250, 500, 1000, 1500, 2000)  # 1 ms 记录间隔下的端点间隔数
CROSS_LENGTHS = (1000, 2000)
BEFORE = 16000
SIDE = 100


def boundary_speed(p, dt):
    t = np.arange(1, len(p))*dt
    # 固定端点位置，在端点外侧的 0.1 s 内拟合速度与加速度。
    return np.linalg.lstsq(np.column_stack((t, t*t)), p[1:]-p[0], rcond=None)[0][0]


def hermite_basis(p, att, left, right, dt):
    if left < SIDE or right+SIDE >= len(p) or right <= left+1 or dt <= 0:
        raise ValueError("位置缺口两侧需各保留 100 个间隔")
    t = np.arange(right-left+1)*dt
    speed = [boundary_speed(p[left-SIDE:left+1][::-1], -dt),
             boundary_speed(p[right:right+SIDE+1], dt)]
    base = CubicHermiteSpline([0, t[-1]], p[[left, right]], speed)(t)
    # 去掉二次积分中具有相同端点值与导数的三次项，姿态修正不改变边界。
    angles = np.unwrap(att[left:right+1].astype(float), axis=0)
    vel = cumulative_trapezoid(angles, t, axis=0, initial=0)
    disp = cumulative_trapezoid(vel, t, axis=0, initial=0)
    trend = CubicHermiteSpline([0, t[-1]], disp[[0, -1]], vel[[0, -1]])(t)
    return base[1:-1], (disp-trend)[1:-1]


def calibrate(p, att, dt):
    """只用前 16 s 的完整记录标定姿态变化与位置残差的关系。"""
    if len(p) != BEFORE or len(att) != BEFORE:
        raise ValueError("标定段应为前 16 s 的完整记录")
    features, targets = [], []
    for width in LENGTHS:
        for mid in range(1100, BEFORE-1100+1, 250):
            lo, hi = mid-width//2, mid+width//2
            base, z = hermite_basis(p, att, lo, hi, dt)
            features.append(z)
            targets.append(p[lo+1:hi]-base)
    coeff, _, rank, _ = np.linalg.lstsq(np.vstack(features), np.vstack(targets), rcond=None)
    if rank != 3:
        raise ValueError("标定段的姿态变化不足")
    return coeff


def fill_gap(p, att, left, right, dt, coeff):
    """返回开区间内的四种估计。禁止向插值过程传入缺口内的原始位置。"""
    if len(att) != len(p) or not np.isfinite(att).all() or not np.isnan(p[left+1:right]).all():
        raise ValueError("请遮蔽缺口内的位置并保留同步姿态")
    base, z = hermite_basis(p, att, left, right, dt)
    known = np.r_[0:left+1, right:len(p)]
    inside = np.arange(left+1, right)
    u = (inside-left)[:, None]/(right-left)
    return {"linear": (1-u)*p[left]+u*p[right],
            "spline": CubicSpline(known, p[known])(inside),
            "hermite": base, "assisted": base+z@coeff}


def edge_speed(p, left, right, dt):
    """接缝两侧各 5 ms 的平均速度差，取两处最大值。"""
    j = np.array([left, right])
    dv = (p[j-5]-2*p[j]+p[j+5])/(5*dt)
    return np.linalg.norm(dv, axis=1).max()


def image_error(image, reference):
    norm = np.linalg.norm(reference)
    delta = np.linalg.norm(abs(image)-abs(reference))/norm
    corr = abs(np.vdot(image, reference))/(np.linalg.norm(image)*norm)
    return 100*delta, corr, 20*np.log10(abs(image).max()/abs(reference).max())


def gap_trials(p, att, dt, coeff, focus, reference):
    rows, examples = [], {}
    fixed = 0
    used = np.zeros(len(p), dtype=bool)
    for width in reversed(LENGTHS):
        left, right = (len(p)-width)//2, (len(p)+width)//2
        inside = slice(left+1, right)
        masked = p.copy()
        masked[inside] = np.nan
        trials = fill_gap(masked, att, left, right, dt, coeff)
        # 从长缺口到短缺口，仅累加新露出的观测，完整图像只用于评价。
        exposed = ~used & np.isfinite(masked[:, 0])
        fixed = fixed+focus(exposed, p[exposed])
        used |= exposed
        for key, estimate in trials.items():
            masked[inside] = estimate
            image = fixed+focus(inside, estimate)
            err = estimate-p[inside]
            dr = np.linalg.norm(estimate, axis=1)-np.linalg.norm(p[inside], axis=1)
            rows.append([width, key, 1000*np.sqrt(np.mean(np.sum(err**2, axis=1))),
                         1000*np.sqrt(np.mean(dr**2)), edge_speed(masked, left, right, dt),
                         *image_error(image, reference)])
            if width in CROSS_LENGTHS:
                examples[key+str(width)] = image
        if width in CROSS_LENGTHS:
            a, b = trials["spline"], trials["assisted"]
            examples["gate"+str(width)] = fixed+focus(inside, b, a)
            examples["phase"+str(width)] = fixed+focus(inside, a, b)
    return rows, examples
