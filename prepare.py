"""从公开产品提取定位样本和同步实测雷达记录。"""
import json
from hashlib import file_digest, sha256
from http.client import IncompleteRead
from io import BytesIO
from itertools import islice
from pathlib import Path
from shutil import copyfileobj
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np

RADAR_URL = "https://hforsten.com/sar.safetensors.zip"
RADAR_HASH = "2fbcb399eb87ce27a081d481ca21cc37aa7306074044d27a60f14130d9d1d624"
RADAR_BYTES = 710662509
DATA = Path(__file__).resolve().parent / "data"
RADAR = DATA / "sar.safetensors"
ZIP_URL = "https://zenodo.org/records/18981905/files/6.Example.zip?download=1"
ZIP_HASH = "b65d5c0a64182a3900b96047353c94dd2facbb5a89253510b1a2c36fc6fb2212"
ZIP_BYTES = 34497134


def seconds(hms):
    h, m, s = map(float, hms)
    return 3600*h + 60*m + s


def prepare_flight(raw):
    if sha256(raw).hexdigest() != ZIP_HASH:
        raise ValueError("PPPH-UAV 压缩包与公开版本不符")
    z = ZipFile(BytesIO(raw))

    def lines(suffix):
        name, = [n for n in z.namelist() if n.endswith(suffix)]
        with z.open(name) as f:
            for line in f:
                yield line.decode("latin-1").rstrip()

    obs = lines(".obs")
    header = []
    for line in obs:
        label = line[60:].strip()
        if label == "END OF HEADER":
            break
        if label in ("COMMENT", "GLONASS SLOT / FRQ #", "GLONASS COD/PHS/BIS"):
            continue
        if label.startswith("SYS /") and line[0] not in "GE":
            continue
        if label in ("TIME OF FIRST OBS", "TIME OF LAST OBS"):
            m = 42 if "FIRST" in label else 44
            line = f"  2022    11     5     9    {m}   29.9910000     GPS         {label}"
        header.append(line)
    header += [f"{'GPS/Galileo subset of FLY_0098.obs':60}COMMENT", f"{'':60}END OF HEADER"]
    epochs, ids = [], set()
    for epoch in obs:
        fields = epoch.split()
        t = seconds(fields[4:7])
        if t > 35070:
            break
        rows = [r for r in islice(obs, int(fields[8])) if r[0] in "GE"]
        if t >= 34949.99:
            epochs.extend([epoch[:32] + f"{len(rows):3}", *rows])
            ids.update(r[:3] for r in rows)
    ids = sorted(ids)
    (DATA / "flight.obs").write_text("\n".join(header + epochs) + "\n", encoding="ascii", newline="\n")

    orbit, clock, bias = {}, {}, {}
    for line in lines(".SP3"):
        if line.startswith("*"):
            t = seconds(line.split()[4:7])
        elif line[0:1] == "P" and line[1:4] in ids and 33000 <= t <= 36900:
            orbit.setdefault(t, {})[line[1:4]] = np.array(line.split()[1:4], float)*1000
    for line in lines(".CLK"):
        if line.startswith("AS ") and line[3:6] in ids:
            f = line.split()
            t = seconds(f[5:8])
            if 34890 <= t <= 35130:
                clock.setdefault(t, {})[f[1]] = float(f[9])
    for line in lines(".BIA"):
        if line.startswith(" OSB "):
            f = line.split()
            if f[2] in ids and f[3] in ("C1C", "C2X"):
                bias[f[2], f[3]] = float(f[7])*1e-9
    # G16 无 C2X，Galileo 只用 E1 载波差分，均不参与双频伪距解。
    osb = [[bias.get((s, key), np.nan) for key in ("C1C", "C2X")] for s in ids]
    np.savez(DATA / "code.npz", ids=ids, orbit_t=list(orbit), clock_t=list(clock),
             xyz=[[row[s] for s in ids] for row in orbit.values()],
             dt=[[row[s] for s in ids] for row in clock.values()], osb=osb)

    stamps = {f[0]: float(f[1])-518400 for f in (r.split(",") for r in
              islice(lines("input_example.csv"), 1, None))}
    rows = ["image,gps_s,lon_deg,lat_deg,h_m"]
    for line in lines("output.txt"):
        name, lon, lat, h, *_ = line.split(",")
        t = stamps[name]
        if 34950 <= t <= 35070:
            rows.append(f"{name},{t:.6f},{lon},{lat},{h}")
    (DATA / "photo.csv").write_text("\n".join(rows) + "\n", encoding="ascii", newline="\n")


def download_archive(url, archive, size):
    """保留已下载的前缀，重试时从下一个字节继续。"""
    failures = 0
    while failures < 6:
        start = archive.stat().st_size if archive.exists() else 0
        if start == size:
            return archive
        if start > size:
            raise ValueError(f"压缩包超过预期大小，请核对 {archive.name}")
        req = Request(url, headers={"Range": f"bytes={start}-"})
        try:
            with urlopen(req, timeout=90) as r:
                if r.status == 206:
                    if r.headers.get("Content-Range") != f"bytes {start}-{size-1}/{size}":
                        raise ValueError(f"{archive.name} 的字节区间或版本不一致")
                elif start or r.status != 200:
                    raise ValueError(f"服务器未按要求续传 {archive.name}")
                with archive.open("ab") as out:
                    copyfileobj(r, out, 64*1024)
        except (OSError, IncompleteRead):
            pass
        advanced = archive.exists() and archive.stat().st_size > start
        failures = 0 if advanced else failures+1
    raise OSError(f"{archive.name} 尚未传完，重新运行可续传")


def prepare_radar(archive):
    with archive.open("rb") as f:
        if file_digest(f, "sha256").hexdigest() != RADAR_HASH:
            raise ValueError("无人机雷达压缩包校验失败")
    temp = RADAR.with_suffix(".part")
    with ZipFile(archive) as z, z.open(RADAR.name) as source, temp.open("wb") as out:
        copyfileobj(source, out, 1024**2)
    temp.replace(RADAR)


def read_radar(path=RADAR):
    """按原文件中的偏移映射差频数据、位置、姿态和扫频计数。"""
    with path.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        if not 0 < n < 65536:
            raise ValueError("雷达文件头长度异常")
        header = json.loads(f.read(n))
    meta = {k: float(v) for k, v in header["__metadata__"].items()}
    if (meta["pri"], meta["sweeps"], meta["samples"]) != (.001, 51200, 19880):
        raise ValueError("实测采样参数与实验设计不符")
    arrays = {}
    for key, kind, shape in [("data", "I16", (51200, 1, 19880)), ("counts", "I32", (51200,)),
                             ("pos", "F32", (51200, 3)), ("att", "F32", (51200, 3))]:
        item = header[key]
        dtype = np.dtype({"I16": "<i2", "I32": "<i4", "F32": "<f4"}[kind])
        start, end = item["data_offsets"]
        if (tuple(item["shape"]) != shape or item["dtype"] != kind or start < 0
                or end-start != np.prod(shape)*dtype.itemsize or end+n+8 > path.stat().st_size):
            raise ValueError(f"雷达字段 {key} 与样例不符")
        arrays[key] = np.memmap(path, dtype, "r", offset=8+n+start, shape=shape)
    if not np.all(np.diff(arrays["counts"]) == 1) or not np.isfinite([arrays["pos"], arrays["att"]]).all():
        raise ValueError("扫频计数不连续或位置姿态缺失")
    return meta, arrays


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    if not all((DATA / name).is_file() for name in ("flight.obs", "photo.csv", "code.npz")):
        archive = download_archive(ZIP_URL, DATA / "flight.zip.part", ZIP_BYTES)
        prepare_flight(archive.read_bytes())
        archive.unlink()
    if not RADAR.exists():
        archive = download_archive(RADAR_URL, DATA / "sar.zip.part", RADAR_BYTES)
        prepare_radar(archive)
        archive.unlink()
    read_radar()
