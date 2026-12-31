"""下载、校验和读取同步雷达数据。"""
import json
from hashlib import file_digest
from http.client import IncompleteRead
from shutil import copyfileobj
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np

from gnss import DATA

RADAR_URL = "https://hforsten.com/sar.safetensors.zip"
RADAR_HASH = "2fbcb399eb87ce27a081d481ca21cc37aa7306074044d27a60f14130d9d1d624"
RADAR_BYTES = 710662509
RADAR = DATA / "sar.safetensors"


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


def prepare_radar():
    if RADAR.is_file():
        return
    print("下载实测回波（约 711 MB）", flush=True)
    archive = download_archive(RADAR_URL, RADAR.with_suffix(".zip.part"), RADAR_BYTES)
    with archive.open("rb") as f:
        digest = file_digest(f, "sha256").hexdigest()
    if digest != RADAR_HASH:
        archive.unlink()
        raise ValueError("雷达压缩包校验失败，请重新运行以下载")
    temp = RADAR.with_suffix(".part")
    with ZipFile(archive) as z, z.open(RADAR.name) as source, temp.open("wb") as out:
        copyfileobj(source, out, 1024**2)
    temp.replace(RADAR)
    archive.unlink()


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
    prepare_radar()
    read_radar()
