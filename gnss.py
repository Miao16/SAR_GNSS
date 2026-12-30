"""无人机双频伪距定位、历元间载波相位差分和多普勒测速。"""
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline, make_interp_spline

DATA = Path(__file__).resolve().parent / "data"
C = 299792458.0
L1 = 1575.42e6
L2 = 1227.60e6


def read_obs(path, ids):
    """RINEX 3.04 单日连续弧，观测列为 C1、L1、GPS C2 和 D1。"""
    columns = {s: j for j, s in enumerate(ids)}
    times, obs, header = [], [], {}
    with open(path, encoding="ascii") as f:
        for line in f:
            label = line[60:].strip()
            if label == "SYS / # / OBS TYPES":
                header[line[0]] = line[6:60].split()
            if label == "APPROX POSITION XYZ":
                xyz = np.array(line[:60].split(), float)
            if label == "END OF HEADER":
                break
        if (header.get("G", [])[:5] != "C1C L1C D1C S1C C2X".split()
                or header.get("E", [])[:3] != ["C1X", "L1X", "D1X"]):
            raise ValueError("需要本样本的 GPS / Galileo 观测列")
        for line in f:
            fields = line.split()
            if fields[:4] != [">", "2022", "11", "05"] or fields[7] != "0":
                raise ValueError("观测日或历元标志与 CODE 产品不符")
            h, m, s = map(float, fields[4:7])
            times.append(3600*h + 60*m + s)
            row = np.full((len(ids), 4), np.nan)
            for _ in range(int(fields[8])):
                r = f.readline()
                if r[:3] not in columns or len(r) < 49 or r[33] not in " 0":
                    raise ValueError("卫星编号、载波或失锁标志异常")
                row[columns[r[:3]]] = (float(r[3:17]), float(r[19:33]), float(r[67:81].strip() or "nan"),
                                       float(r[35:49].strip() or "nan"))
            obs.append(row)
    obs = np.asarray(obs)
    if len(times) < 2 or not np.allclose(np.diff(times), 0.2) or not np.isfinite(obs[:, :, [0, 1, 3]]).all():
        raise ValueError("样本必须是完整的 5 Hz 连续弧")
    return np.array(times), xyz, obs


def satellite_states(t, p1, product, approx):
    """发射时刻星位转到接收时刻地固系，返回卫星钟差（米）。"""
    xyz = np.empty((*p1.shape, 3))
    clocks = np.empty_like(p1)
    for j in range(p1.shape[1]):
        orbit = make_interp_spline(product["orbit_t"], product["xyz"][:, j], k=7)
        clk_t, clk = product["clock_t"], product["dt"][:, j]
        tx = t - p1[:, j]/C
        if tx.min() < clk_t[0] or tx.max() > clk_t[-1]:
            raise ValueError("卫星钟差未覆盖观测时段")
        tx -= np.interp(tx, clk_t, clk)
        r, v = orbit(tx), orbit(tx, nu=1)
        clocks[:, j] = C*np.interp(tx, clk_t, clk) - 2*(r*v).sum(axis=1)/C
        angle = 7.2921151467e-5 * np.linalg.norm(r - approx, axis=1)/C
        co, si = np.cos(angle), np.sin(angle)
        x, y, z = r.T
        xyz[:, j] = np.column_stack((co*x + si*y, co*y - si*x, z))
    return xyz, clocks


def fix(sat, obs, weight, initial):
    x = initial.copy()
    b = 0.0
    for _ in range(8):
        d = x - sat
        rho = np.linalg.norm(d, axis=1)
        a = np.column_stack((d/rho[:, None], np.ones(len(d))))
        step, _, rank, _ = np.linalg.lstsq(weight[:, None]*a, weight*(obs-rho-b), rcond=None)
        if rank < 4:
            raise ValueError("卫星几何不足以解算位置与钟差")
        x += step[:3]
        b += step[3]
        if np.linalg.norm(step) < 1e-5:
            return x, b, np.sqrt(np.mean((obs-np.linalg.norm(x-sat, axis=1)-b)**2))
    raise ValueError("定位迭代未收敛")


def tdcp(sat, phase, weights, initial):
    pos = [initial]
    residual = []
    for i, delta in enumerate(np.diff(phase, axis=0), 1):
        prev = np.linalg.norm(sat[i-1]-pos[-1], axis=1)
        x, _, rms = fix(sat[i], prev+delta, weights[i], pos[-1])
        pos.append(x)
        residual.append(rms)
    return np.array(pos), np.array(residual)


def photo_positions(path):
    t, lon, lat, h = np.loadtxt(path, delimiter=",", skiprows=1, usecols=(1, 2, 3, 4)).T
    lat, lon = np.deg2rad([lat, lon])
    e2 = 6.69437999014e-3
    n = 6378137/np.sqrt(1-e2*np.sin(lat)**2)
    r = (n+h)*np.cos(lat)
    return t, np.column_stack((r*np.cos(lon), r*np.sin(lon), (n*(1-e2)+h)*np.sin(lat)))


def velocity(t, pos, sat, doppler, corr, weight):
    """D1 的单位为 Hz。星位已转到接收时刻地固系，第四个未知量为钟漂。"""
    e = pos[:, None, :]-sat
    e /= np.linalg.norm(e, axis=2, keepdims=True)
    vs = np.gradient(sat, t, axis=0, edge_order=2)
    rate = -C/L1*doppler+np.gradient(corr, t, axis=0, edge_order=2)+(e*vs).sum(axis=2)
    v = []
    for los, y, w in zip(e, rate, weight):
        a = np.column_stack((los, np.ones(len(y))))
        sol, _, rank, _ = np.linalg.lstsq(w[:, None]*a, w*y, rcond=None)
        if rank < 4:
            raise ValueError("卫星几何不足以估计速度和钟漂")
        v.append(sol[:3])
    return np.asarray(v)


def solve(data=DATA, stride=1):
    with np.load(data / "code.npz") as z:
        product = dict(z)
    ids, bias = product["ids"], product["osb"]
    rx, approx, obs = read_obs(data / "flight.obs", ids)
    if stride not in (1, 2, 5):
        raise ValueError("仅比较 5、2.5 和 1 Hz")
    rx = rx[::stride]
    p1, l1, p2, d1 = obs[::stride].transpose(2, 0, 1)
    sat, cb = satellite_states(rx, p1, product, approx)
    d = sat - approx
    sin_el = (d @ (approx/np.linalg.norm(approx)))/np.linalg.norm(d, axis=2)
    visible = sin_el.min(axis=0) >= np.sin(np.deg2rad(10))
    gps = visible & np.char.startswith(ids, "G") & np.isfinite(p2).all(axis=0) & np.isfinite(bias).all(axis=1)
    gal = visible & np.char.startswith(ids, "E")
    # 航段高程约 1.55 km，天顶总延迟近似为 2 m。
    corr = cb - 2.0/sin_el
    p1c, p2c = p1-C*bias[:, 0], p2-C*bias[:, 1]
    code = (L1**2*p1c-L2**2*p2c)/(L1**2-L2**2) + corr
    phase = C/L1*l1 + corr
    spp, b, rms = zip(*(fix(r[gps], y[gps], w[gps], approx) for r, y, w in zip(sat, code, sin_el)))
    t = rx - np.array(b)/C
    spp = np.array(spp)
    gps_pos, gr = tdcp(sat[:, gps], phase[:, gps], sin_el[:, gps], spp[0])
    gps_pos += (spp-gps_pos).mean(axis=0)
    photo_t, photo = photo_positions(data / "photo.csv")
    # 相位差包含视线方向变化，初始坐标用首两次曝光的位置外推。
    start = photo[0] + (t[0]-photo_t[0])*(photo[1]-photo[0])/(photo_t[1]-photo_t[0])
    gal_pos, er = tdcp(sat[:, gal], phase[:, gal], sin_el[:, gal], start)
    gal_pos += photo[0]-CubicSpline(t, gal_pos)(photo_t[0])
    vg = velocity(t, gps_pos, sat[:, gps], d1[:, gps], corr[:, gps], sin_el[:, gps])
    ve = velocity(t, gal_pos, sat[:, gal], d1[:, gal], corr[:, gal], sin_el[:, gal])
    return dict(t=t, spp=spp, gps=gps_pos, gal=gal_pos, photo_t=photo_t, photo=photo,
                gps_v=vg, gal_v=ve,
                spp_rms=np.array(rms), gps_rms=gr, gal_rms=er, b=np.array(b),
                gps_ids=ids[gps], gal_ids=ids[gal])
