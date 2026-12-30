"""复现数值表和作图所需中间量。"""
import csv

import numpy as np
from scipy.signal import find_peaks

from autofocus import N, cuts, measured_aperture
from experiment import (BUILD, CENTER, MIDDLE, OUT, PAIR, boat_case, centered, estimate_speed,
                        interpolants, local_axes, range_stats, scatterers, tracks)
from gnss import solve
from prepare import read_radar
from sar import T, TIME, backproject, compress, contrast, entropy, moving_image, oversample, simulate

CENTERS = range(T//2, 120, T)


def table(name, header, rows):
    with (OUT / (name+".csv")).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header.split())
        for row in rows:
            w.writerow([f"{v:.9f}" if isinstance(v, (float, np.floating)) else v for v in row])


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


def midpoints(sol, paths, axes):
    # 利用 Galileo 的真实中间历元，比较相对两端连线的位移。
    t = sol["t"]-sol["t"][0]
    tm = t[1::2]
    u = ((tm-t[:-1:2])/(t[2::2]-t[:-1:2]))[:, None]
    e = sol["gal"]
    actual = (e[1::2]-e[:-1:2]-u*(e[2::2]-e[:-1:2])) @ axes.T
    los = CENTER/np.linalg.norm(CENTER)
    chord = paths["linear"](tm)
    pred = [(path(tm)-chord) @ los for path in paths.values()]
    table("midpoint", "time_s gal_mm linear_mm spline_mm velocity_mm",
          np.column_stack([tm, 1000*(actual @ los), *(1000*y for y in pred)]))


def localization(sol):
    axes = local_axes(sol["gal"])
    reference = interpolants(sol, axes, "gal")
    paths = {}
    for stride in (1, 2, 5):
        nodes = sol if stride == 1 else solve(stride=stride)
        assert np.allclose(sol["t"][::stride], nodes["t"], rtol=0, atol=1e-8)
        paths[5/stride] = interpolants(nodes, axes)
        if stride == 2:
            midpoints(sol, paths[2.5], axes)
            table("positions", "gps_s x_m y_m z_m vx_ms vy_ms vz_ms",
                  np.column_stack([nodes["t"], nodes["gps"], nodes["gps_v"]]))
    return paths, reference


def pair_experiment(sol):
    paths, reference = localization(sol)
    scores, profiles, crossed = [], [], []
    x = np.arange(-1800, 1801)/100
    for mid in CENTERS:
        print(f"双点成像  {mid} s", flush=True)
        for name in ("spline", "linear", "velocity"):
            truth = centered(reference[name], mid)
            rc = oversample(compress(simulate(truth, PAIR, seed=mid)))
            ideal = abs(backproject(rc, truth, x, 0.))
            scale = ideal.max()
            assert pair_score(x, ideal)[-1]
            for hz in ((1, 2.5, 5) if name == "spline" else (2.5,)):
                for method, path in paths[hz].items():
                    pos = centered(path, mid)
                    _, residual, eta = range_stats(pos, truth)
                    cut = abs(backproject(rc, pos, x, 0.))
                    scores.append([mid, name, hz, method, 1000*residual.std(), eta,
                                   *pair_score(x, cut), 20*np.log10(cut.max()/scale)])
                    if hz == 2.5 and name == "spline":
                        profiles.append(cut[abs(x) <= 1.5]/scale)
            if name != "spline":
                continue
            positions = {key: centered(f, mid) for key, f in paths[2.5].items()}
            for gate, phase in (("linear", "velocity"), ("velocity", "linear")):
                cut = abs(backproject(rc, positions[gate], x, 0., phase_pos=positions[phase]))
                crossed.append([mid, gate, phase, *pair_score(x, cut)])
            if mid == MIDDLE:
                positions["reference"] = truth
                xx, y = x[abs(x) <= 1.5], np.arange(-45, 46)/25
                maps = {k: backproject(rc, pos, xx, y[:, None])/scale for k, pos in positions.items()}
                np.savez(BUILD/"double.npz", x=xx, y=y, **maps)
    table("crossed", "center_s gate phase error_m dip_db resolved", crossed)
    table("targets", "center_s reference hz method residual_mm coherence error_m dip_db resolved delta_db", scores)
    np.savez(BUILD/"profiles.npz", x=x[abs(x) <= 1.5], profiles=profiles)


def radar_experiment():
    meta, radar = read_radar()
    ranges, quality, corrections, widths = [], [], [], []
    for start in range(0, 48000, N):
        t = start*meta["pri"]
        print(f"实测回波成像  {t:g}–{t+N*meta['pri']:g} s", flush=True)
        images, phase, stats, scores = measured_aperture(meta, radar, start)
        ranges.extend([t, *row] for row in stats)
        quality.extend([t, *row] for row in scores)
        widths.extend([t, *row] for row in cuts(images))
        corrections.extend([t+j*meta["pri"], *row] for j, row in enumerate(phase))
        np.savez(BUILD/f"image{start//1000}.npz", **images)
    table("range", "start_s method rms_mm", ranges)
    table("quality", "start_s region method entropy contrast share_pct peak_db", quality)
    table("widths", "start_s method radial_m peak_m width_m", widths)
    table("phase", "time_s single_rad focused_rad", corrections)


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


if __name__ == "__main__":
    from argparse import ArgumentParser
    from figures import boat_figures, draw, setup

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--ship", action="store_true", help="单独运行早期的运动目标仿真")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    BUILD.mkdir(exist_ok=True)
    setup()
    s = solve()
    if args.ship:
        cross_motion(s)
        speed_check(s)
        boats(s)
        boat_figures()
    else:
        pair_experiment(s)
        radar_experiment()
        draw(s)
