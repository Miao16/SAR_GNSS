"""无人机 GNSS 双点仿真与实测 SAR 自聚焦。"""
import csv
import os

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")

import numpy as np
from scipy.signal import find_peaks

from autofocus import N, cuts, measured_aperture
from experiment import BUILD, CENTER, MIDDLE, OUT, PAIR, centered, interpolants, local_axes, range_stats
from gnss import solve
from prepare import prepare_radar, read_radar
from sar import T, backproject, compress, oversample, simulate

CENTERS = range(T//2, 120, T)


def table(name, header, rows):
    with (OUT / (name+".csv")).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header.split())
        for row in rows:
            w.writerow([f"{v:.9f}" if isinstance(v, (float, np.floating)) else v for v in row])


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
    print("双点仿真，30 个孔径", flush=True)
    for mid in CENTERS:
        for name in ("spline", "linear", "velocity"):
            truth = centered(reference[name], mid)
            rc = oversample(compress(simulate(truth, PAIR, seed=mid)))
            ideal = abs(backproject(rc, truth, x, 0.))
            scale = ideal.max()
            assert pair_score(x, ideal)[-1]
            for hz in ((1, 2.5, 5) if name == "spline" else (2.5,)):
                for method, path in paths[hz].items():
                    pos = centered(path, mid)
                    residual, eta = range_stats(pos, truth)
                    cut = abs(backproject(rc, pos, x, 0.))
                    scores.append([mid, name, hz, method, 1000*residual.std(), eta,
                                   *pair_score(x, cut), 20*np.log10(cut.max()/scale)])
                    if hz == 2.5 and name == "spline":
                        profiles.append(cut[abs(x) <= 1.5]/scale)
            # 只在主参考航迹下交叉替换取样和校相航迹。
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


if __name__ == "__main__":
    from figures import draw, setup

    setup()
    prepare_radar()
    OUT.mkdir(exist_ok=True)
    sol = solve()
    pair_experiment(sol)
    radar_experiment()
    draw(sol)
