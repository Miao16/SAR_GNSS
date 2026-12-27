"""从原始公开产品提取本实验的小样本。日常运行直接用 data/。"""
import json
from hashlib import sha256
from http.client import IncompleteRead
from io import BytesIO
from itertools import islice
from pathlib import Path
from struct import unpack_from
from urllib.request import Request, urlopen
from zipfile import ZipFile
from zlib import decompressobj

import numpy as np

RADAR_URL = "https://hforsten.com/sar.safetensors.zip"
RADAR_HASH = "c0a38baf43b5586f53f4ea3a81594f8d5d1621e1740508b83b9b3677b8f264ed"
RADAR_BYTES = 54 * 1024**2
DATA = Path(__file__).resolve().parent / "data"
ZIP_URL = "https://zenodo.org/records/18981905/files/6.Example.zip?download=1"
ZIP_HASH = "b65d5c0a64182a3900b96047353c94dd2facbb5a89253510b1a2c36fc6fb2212"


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


def radar_prefix():
    block = 6 * 1024**2
    buf = bytearray()
    for start in range(0, RADAR_BYTES, block):
        end = start + block - 1
        req = Request(RADAR_URL, headers={"Range": f"bytes={start}-{end}"})
        for attempt in range(3):
            try:
                with urlopen(req, timeout=120) as r:
                    if r.status != 206 or not r.headers.get("Content-Range", "").startswith(f"bytes {start}-{end}/"):
                        raise ValueError("服务器未返回指定的扫频数据片段")
                    chunk = r.read()
                    if len(chunk) != block:
                        raise OSError("扫频数据不完整")
                    buf.extend(chunk)
                break
            except (OSError, IncompleteRead):
                if attempt == 2:
                    raise
    return buf


def prepare_radar(raw):
    """Forstén 无人机样例。仅解压前 4 s 回波，保留末端的额外位置节点。"""
    if sha256(raw).hexdigest() != RADAR_HASH:
        raise ValueError("无人机雷达样例校验失败")
    offset = 30 + sum(unpack_from("<HH", raw, 26))
    n = 4000
    # 此版本首个 ZIP 条目为 safetensors，回波起点在未压缩文件的 1434088 字节处。
    buf = decompressobj(-15).decompress(raw[offset:], 1434088 + n*19880*2)
    start = 8 + int.from_bytes(buf[:8], "little")
    header = json.loads(buf[8:start])
    meta = header["__metadata__"]

    def array(key, dtype, rows):
        dim = header[key]["shape"][1:]
        off = start + header[key]["data_offsets"][0]
        size = rows * int(np.prod(dim))
        return np.frombuffer(buf, dtype=dtype, count=size, offset=off).reshape(rows, *dim)

    pos = array("pos", "<f4", n+1)
    counts = array("counts", "<i4", n+1)
    beat = array("data", "<i2", n)[:, 0]
    if not np.all(np.diff(counts) == 1) or not np.isfinite(pos).all():
        raise ValueError("扫频计数不连续或位置缺失")
    np.savez(DATA / "sweeps.npz", beat=beat, pos=pos, counts=counts, pri=float(meta["pri"]),
             bw=float(meta["bw"]), fs=float(meta["fsample"]), fc=float(meta["fc"]))


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    with urlopen(ZIP_URL, timeout=120) as response:
        prepare_flight(response.read())
    prepare_radar(radar_prefix())
