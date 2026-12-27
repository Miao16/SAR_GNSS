"""复现数值表和作图所需中间量。"""
import csv

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import find_peaks

from experiment import (BUILD, MIDDLE, OUT, PAIR, boat_case, error_shapes, estimate_speed, measured,
                        point_case, point_maps, range_stats, scatterers, tracks)
from gnss import solve
from sar import K, T, TIME, backproject, compress, contrast, entropy, moving_image, oversample, simulate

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


def pair_score(x, cut):
    peaks = find_peaks(cut)[0]
    if len(peaks) < 2:
        return np.nan, np.nan, 0
    idx = peaks[np.argsort(cut[peaks])[-2:]]
    error = max(abs(np.sort(x[idx]) - [a for a, _, _ in PAIR]))
    dip = 20*np.log10(cut[idx].min()/max(cut[x == 0].item(), 1e-30))
    return error, dip, int(error <= 0.10 and dip >= 3)


def points(sol):
    stats, channels, scores, profiles = [], [], [], []
    for mid in CENTERS:
        rows, cuts, rc, x, pos, raw = point_case(sol, mid)
        stats.extend(rows)
        for gate in ("spp", "gps"):
            for phase in ("spp", "gps"):
                cut = cuts[gate] if gate == phase else abs(backproject(rc, pos[gate], x, 0., phase_pos=pos[phase]))
                channels.append([mid, gate, phase, 20*np.log10(cut.max()/cuts["spp"].max())])
        pair = oversample(compress(simulate(pos["gal"], PAIR, seed=mid)))
        for name, path in pos.items():
            cut = abs(backproject(pair, path, x, 0.))
            scores.append([mid, name, *pair_score(x, cut)])
            profiles.append(cut[abs(x) <= 1])
        if mid == MIDDLE:
            np.savez(BUILD / "point.npz", **point_maps(rc, pos))
            np.savez(BUILD / "cuts.npz", x=x, **cuts)
            np.savez(BUILD / "raw.npz", raw=raw, profiles=rc)
            errors = error_shapes(rc, pos["gal"], x)
            np.savez(BUILD / "errors.npz", x=x, **errors)
            table("shapes", "error peak_db offset_m coherence",
                  [[k, 20*np.log10(v.max()/cuts["gal"].max()), x[v.argmax()],
                    abs(np.exp(1j*K*errors[k+"_error"]).mean())]
                   for k, v in errors.items() if not k.endswith("_error")])
            table("resolution", "method width_m pslr_db islr_db",
                  [[k, *mainlobe(x, cuts[k])] for k in ("gps", "gal")])
    np.savez(BUILD / "pairs.npz", x=x[abs(x) <= 1], profiles=profiles)
    table("pairs", "center_s method error_m dip_db resolved", scores)
    table("channels", "center_s gate phase gain_db", channels)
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


def airborne():
    x, y, images, stats = measured()
    np.savez(BUILD / "airborne.npz", x=x, y=y, **images)
    table("nodes", "method residual_mm coherence", stats)
    baseline = abs(images["line"]).max()
    table("airborne", "method gain_db entropy contrast",
          [[name, 20*np.log10(abs(im).max()/baseline), entropy(im), contrast(im)]
           for name, im in images.items()])
    rows = []
    for side_y, iy in (("-", y < 0), ("+", y >= 0)):
        for side_x, ix in (("-", x < 0), ("+", x >= 0)):
            patch = np.ix_(iy, ix)
            a, b = images["line"][patch], images["full"][patch]
            rows.append([side_x, side_y, a.size, 20*np.log10(abs(b).max()/abs(a).max()),
                         entropy(a), entropy(b), contrast(a), contrast(b)])
    assert sum(row[2] for row in rows) == x.size*y.size
    table("regions", "x y pixels gain_db H_line H_full C_line C_full", rows)


if __name__ == "__main__":
    from figures import draw

    OUT.mkdir(exist_ok=True)
    BUILD.mkdir(exist_ok=True)
    s = solve()
    navigation(s)
    sampling(s)
    points(s)
    airborne()
    cross_motion(s)
    speed_check(s)
    boats(s)
    draw(s)
