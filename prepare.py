"""从原始公开产品提取本实验的小样本。日常运行直接用 data/。"""
from hashlib import sha256
from http.client import IncompleteRead
from zlib import decompress
from io import BytesIO
from itertools import islice
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile
from xml.etree import ElementTree

import numpy as np
from scipy.fft import ifft, ifftshift
from scipy.ndimage import map_coordinates

SCENE = "CAPELLA_C03_SM_CPHD_HH_20210404125915_20210404125919"
RADAR_URL = f"https://capella-open-data.s3.amazonaws.com/data/2021/4/4/{SCENE}/{SCENE}.cphd"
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


def part(start, size, url=RADAR_URL):
    end = start + size - 1
    req = Request(url, headers={"Range": f"bytes={start}-{end}"})
    for attempt in range(3):
        try:
            with urlopen(req, timeout=120) as r:
                if r.status != 206 or not r.headers.get("Content-Range", "").startswith(f"bytes {start}-{end}/"):
                    raise ValueError("服务器未返回指定片段")
                return r.read()
        except (OSError, IncompleteRead):
            if attempt == 2:
                raise


def prepare_radar():
    # 仅此产品的 CPHD 1.0.1 固定布局，偏移、端序和单位见原始 XML。
    header = part(0, 11968)
    if sha256(header).hexdigest() != "7af80b675f6c268e475b34eea89ae26c5a56a4c4d87615de5713269cb397daf6":
        raise ValueError("CPHD 头与目标产品不符")
    xml = ElementTree.fromstring(header[1024:1024+10903])

    def vector(name):
        return np.array([float(x.text) for x in xml.find(".//{*}"+name)])

    axes = np.array([vector("uIAX"), vector("uIAY")])
    axes = np.vstack((axes, np.cross(*axes)))
    first, n, width = 20480, 6144, 6147
    raw = part(11968+first*256, n*256)
    if sha256(raw).hexdigest() != "8b80b1ef8abd256845b5be1455737c79d48a77243ae0b68b1c3ef11fa05689b4":
        raise ValueError("逐脉冲参数校验失败")
    p = np.frombuffer(raw, ">f8").reshape(n, 32)
    valid = p[:, 31].view(">i8") == 1
    fc = p[0, 29] + (width//2)*p[0, 30]
    dr = 299792458/(2*width*p[0, 30])
    digest = sha256()
    rc = np.empty((n, 224), np.complex64)
    for i in range(0, n, 512):
        raw = part(10095296+(first+i)*width*4, 512*width*4)
        digest.update(raw)
        spectrum = np.frombuffer(raw, ">i2").astype("f4").view("c8").reshape(512, width)
        spectrum *= p[i:i+512, 17, None]
        rc[i:i+512] = ifft(ifftshift(spectrum, axes=1), axis=1)[:, 320:544]
    if digest.hexdigest() != "99c142bc9e224de69f3934b9b83db021dafc1482e21941e6813bf69ab3574991":
        raise ValueError("相位历史校验失败")
    rc[~valid] = 0
    np.savez_compressed(DATA / "estuary.npz", rc=rc, t=p[:, 0], tx=p[:, 1:4], rx=p[:, 8:11],
                        srp=p[:, 14:17], valid=valid, origin=vector("ECF"), axes=axes,
                        fc=fc, dr=dr, gate=320)


def prepare_geo():
    """同景 GEO 只用于核对成像，仅读取第 21 行的两块相邻 TIFF 瓦片。"""
    url = RADAR_URL.replace("_CPHD_", "_GEO_").replace(".cphd", ".tif")
    buf = part(70314828, 624695, url)
    if sha256(buf).hexdigest() != "e8eb79ca8eb90398b2fed12c46c78057f8dd28ec931d0ddd3216df2832ffa11f":
        raise ValueError("GEO 影像校验失败")
    geo = np.hstack([np.frombuffer(decompress(b), "<u2").reshape(512, 512)
                     for b in (buf[:316664], buf[316664:])])
    # 同景局部米制坐标到 UTM 51N 瓦片像素中心的仿射变换，推导见 data/README.md。
    x, y = np.meshgrid(np.arange(-120, 121), np.arange(-100, 101))
    row = 291.770400 - 0.272379828*x - 1.21970844*y
    col = 379.404279 + 1.21970855*x - 0.272379748*y
    np.save(DATA / "geo.npy", map_coordinates(geo.astype("f"), (row, col), order=1))


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    with urlopen(ZIP_URL, timeout=120) as response:
        prepare_flight(response.read())
    prepare_radar()
    prepare_geo()
