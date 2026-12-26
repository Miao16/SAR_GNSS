"""复现数值表和作图所需中间量。"""
import csv

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import find_peaks

from experiment import (BUILD, MIDDLE, OUT, boat_case, error_shapes, estimate_speed, measured,
                        point_case, point_maps, range_stats, scatterers, tracks)
from gnss import solve
from sar import (K, T, TIME, compress, contrast, entropy, moving_image, oversample, simulate)

CENTERS = range(T//2, 120, T)


def table(name, header, rows):
    with (OUT / (name+".csv")).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header.split())
        for row in rows:
            w.writerow([f"{v:.9f}" if isinstance(v, (float, np.floating)) else v for v in row])


def navigation(sol):
    def rms(v):
        return np.sqrt(np.mean(np.sum(v**2, axis=1)))

    rows = []
    for key in ("spp", "gps", "gal"):
        diff = CubicSpline(sol["t"], sol[key])(sol["photo_t"])-sol["photo"]
        rows.append([key, *diff.mean(axis=0), rms(diff), rms(diff-diff.mean(axis=0))])
    table("navigation", "method dx_m dy_m dz_m rms_m centered_rms_m", rows)
    table("track", "gps_s clock_m spp_x spp_y spp_z gps_x gps_y gps_z gal_x gal_y gal_z",
          np.column_stack([sol[k] for k in ("t", "b", "spp", "gps", "gal")]))


def sampling(sol):
    rows = []
    for stride in (1, 2, 5, 10):
        sub = {k: sol[k][::stride] for k in ("t", "gal", "gps", "spp")}
        for mid in CENTERS:
            p = tracks(sub, mid)["gps"]
            _, d, eta = range_stats(p, tracks(sol, mid)["gal"])
            rows.append([mid, 5/stride, 1000*d.std(), eta])
    table("sampling", "center_s gnss_hz residual_mm coherence", rows)


def mainlobe(x, cut):
    peak = cut.argmax()
    minima = find_peaks(-cut)[0]
    left, right = minima[minima < peak][-1], minima[minima > peak][0]
    main = cut[left:right+1]
    side = np.r_[cut[:left], cut[right+1:]]
    half = cut[peak]**2/2
    lo = np.interp(half, cut[left:peak+1]**2, x[left:peak+1])
    hi = np.interp(half, cut[right:peak-1:-1]**2, x[right:peak-1:-1])
    width = hi-lo
    return width, 20*np.log10(side.max()/main.max()), 10*np.log10((side@side)/(main@main))


def points(sol):
    stats = []
    for mid in CENTERS:
        rows, cuts, rc, x, pos, raw = point_case(sol, mid)
        stats.extend(rows)
        if mid == MIDDLE:
            np.savez(BUILD / "point.npz", **point_maps(rc, pos))
            np.savez(BUILD / "cuts.npz", x=x, **cuts)
            np.savez(BUILD / "raw.npz", raw=raw, profiles=rc[:, ::4])
            errors = error_shapes(rc, pos["gal"], x)
            np.savez(BUILD / "errors.npz", x=x, **errors)
            table("shapes", "error peak_db offset_m coherence",
                  [[k, 20*np.log10(v.max()/cuts["gal"].max()), x[v.argmax()],
                    abs(np.exp(1j*K*errors[k+"_error"]).mean())]
                   for k, v in errors.items() if not k.endswith("_error")])
            table("resolution", "method width_m pslr_db islr_db",
                  [[k, *mainlobe(x, cuts[k])] for k in ("gps", "gal")])
    table("points", "center_s method residual_mm coherence peak_db offset_m fraction", stats)


def boats(sol):
    rows = []
    for mid in CENTERS:
        a = boat_case(sol, mid)
        if mid == MIDDLE:
            np.savez(BUILD / "boat.npz", **a)
        rows.append([mid, a["truth"], a["speed"], entropy(a["static"]), entropy(a["estimated"]),
                     entropy(a["known"]), entropy(a["reference"]),
                     contrast(a["static"]), contrast(a["estimated"])])
    table("boats", "center_s true_ms estimated_ms H_static H_est H_known H_ref C_static C_est", rows)


def speed_check(sol):
    rows = []
    for v in (-1.37, 0., 0.43, 1.37, 2.73, 3.84, 4.92):
        a = boat_case(sol, MIDDLE, v)
        rows.append([v, a["speed"], a["speed"]-v, entropy(a["static"]), entropy(a["estimated"])])
    table("speeds", "true_ms estimated_ms error_ms H_static H_est", rows)


def cross_motion(sol):
    p = tracks(sol, MIDDLE)
    # 保持同一组散射点、噪声和沿航向速度，另加未建模的横向速度。
    across = 0.25*TIME
    ref = p["gal"].copy()
    ref[:, 1] -= across
    rc = oversample(compress(simulate(ref, scatterers(), 2.73, seed=MIDDLE+100)))
    v = estimate_speed(rc, p["gps"])[0]
    x, y = np.linspace(-27, 27, 676), np.linspace(-5, 5, 81)
    wrong = moving_image(rc, p["gps"], x, y[:, None], v)
    corrected = p["gps"].copy()
    corrected[:, 1] -= across
    right = moving_image(rc, corrected, x, y[:, None], 2.73)
    np.savez(BUILD / "cross.npz", x=x, y=y, wrong=wrong, right=right, speed=v)
    table("cross", "model vx_ms vy_ms entropy centroid_m",
          [[key, vx, vy, entropy(im), (abs(im)**2*x).sum()/(abs(im)**2).sum()]
           for key, vx, vy, im in (("along", v, 0., wrong), ("both", 2.73, 0.25, right))])


def estuary():
    a = measured()
    table("sensitivity", "signed_rms_mm coherence peak_db entropy", a["sensitivity"])
    np.savez(BUILD / "real.npz", **a)
    aligned = np.roll(a["geo"], a["shift"], axis=(0, 1))
    if np.max(abs(a["shift"])) >= 20:
        raise ValueError("配准平移超出评估边界")
    rows = []

    def corr(im, ref, left=20):
        region = np.s_[20:-20, left:-20]
        return np.corrcoef(abs(im[region]).ravel(), ref[region].ravel())[0, 1]

    for key in ("chord", "auto", "curve", "full"):
        im = a[key]
        rows.append([key, abs(a[key+"_error"]).max(), 20*np.log10(abs(im).max()/abs(a["full"]).max()),
                     entropy(im), contrast(im), corr(im, a["geo"]), corr(im, aligned),
                     entropy(im[:, 121:]), corr(im, aligned, 121)])
    table("estuary", "method max_error_m peak_db entropy contrast corr_raw corr_aligned H_right corr_right", rows)
    table("ablation", "method peak_db entropy contrast corr_right",
          [[key, 20*np.log10(abs(a[key]).max()/abs(a["full"]).max()), entropy(a[key]),
            contrast(a[key]), corr(a[key], aligned, 121)] for key in ("chord", "gate", "phase", "full")])
    table("registration", "dx_m dy_m estimated_bow_m", [[*a["shift"][::-1], a["delta"].max()]])


if __name__ == "__main__":
    from figures import draw

    OUT.mkdir(exist_ok=True)
    BUILD.mkdir(exist_ok=True)
    s = solve()
    navigation(s)
    sampling(s)
    points(s)
    estuary()
    cross_motion(s)
    speed_check(s)
    boats(s)
    draw(s)
