"""距离压缩、时域反投影和聚焦度量。长度用米，时间用秒。"""
import numpy as np
from scipy.fft import rfft
from scipy.signal import fftconvolve, resample

from gnss import C

FC, BW, FS = 5.4e9, 180e6, 320e6
PRF, T = 256, 4
TIME = (np.arange(PRF*T)+0.5)/PRF - T/2
DR = C/(2*FS)
R0 = np.hypot(480, 150) - 256*DR
K = 4*np.pi*FC/C
PULSE = 256/FS


def chirp(t):
    return np.where(abs(t) <= PULSE/2, np.exp(1j*np.pi*(BW/PULSE)*t**2), 0)


def simulate(pos, targets, speed=0, seed=42):
    """每行目标为 (沿航向位置, 横向位置, 复振幅)。"""
    rng = np.random.default_rng(seed)
    raw = (rng.standard_normal((2, len(TIME), 512))*0.05/np.sqrt(2))
    raw = raw[0] + 1j*raw[1]
    fast = np.arange(raw.shape[1])/FS
    px, py, pz = pos.T
    for x, y, amp in targets:
        r = np.sqrt((px-x-speed*TIME)**2 + (py-y)**2 + pz**2) - R0
        raw += (amp*np.exp(-1j*K*r))[:, None]*chirp(fast-2*r[:, None]/C)
    return raw.astype("complex64")


def compress(raw):
    replica = chirp(np.arange(-128, 129)/FS).astype("complex64")
    return fftconvolve(raw, replica[None, ::-1].conj(), mode="same", axes=1)/len(replica)


def oversample(profiles):
    return resample(profiles, 4*profiles.shape[1], axis=1)


def fmcw_profiles(beat, fs, bw):
    """实测差频信号。保留覆盖成像区的距离门，四倍补零减小插值误差。"""
    m = beat.shape[1]
    dr = C/(8*bw)
    j = np.arange(int(1100/dr), int(1230/dr))
    f = fs*j/(4*m)
    # 相位基准移到扫频中心，同时校正残余视频相位。
    phasor = np.exp(-1j*np.pi*(j/4 + f**2*m/(fs*bw))).astype("complex64")
    window = np.hamming(m+1)[:-1].astype("float32")
    profiles = np.empty((len(beat), len(j)), "complex64")
    for i in range(0, len(beat), 64):
        spectrum = rfft(beat[i:i+64]*window, n=4*m, norm="forward")
        profiles[i:i+64] = spectrum[:, j].conj()*phasor
    # 采用数据作者给出的 0.5 m 等效系统距离延迟。
    return profiles, j[0]*dr - 0.5, dr


def pulse_terms(profiles, pos, x, y, r0, dr, k, phase_pos=None):
    """每个脉冲对候选像素的复贡献。r0 为首个距离门对应的单程斜距。"""
    n = len(pos)
    if len(profiles) != n or n == 0 or dr <= 0:
        raise ValueError("回波、轨迹或距离门不匹配")
    if phase_pos is not None and phase_pos.shape != pos.shape:
        raise ValueError("包络轨迹与相位轨迹的采样不匹配")
    for i, (px, py, pz) in enumerate(pos):
        r = np.sqrt((px-x)**2 + (py-y)**2 + pz**2) - r0
        q = r/dr
        if q.min() < 0 or q.max() >= profiles.shape[1]-1:
            raise ValueError("成像区域越出距离门")
        j = q.astype(np.int32)
        a = q-j
        s = profiles[i, j]*(1-a) + profiles[i, j+1]*a
        # 消融实验单独更换相位所用的轨迹，保留上面的包络取样。
        if phase_pos is not None:
            px, py, pz = phase_pos[i]
            r = np.sqrt((px-x)**2 + (py-y)**2 + pz**2) - r0
        yield s*np.exp(1j*k*r)


def backproject(profiles, pos, x, y, r0=R0, dr=DR/4, k=K, weights=None, *, phase_pos=None):
    w = np.ones(len(pos)) if weights is None else np.asarray(weights)
    if w.shape != (len(pos),) or w.sum() <= 0:
        raise ValueError("无有效脉冲")
    image = np.zeros(np.broadcast_shapes(np.shape(x), np.shape(y)), complex)
    for i, term in enumerate(pulse_terms(profiles, pos, x, y, r0, dr, k, phase_pos)):
        image += w[i]*term
    return image/w.sum()


def entropy(image):
    power = np.abs(image)**2
    total = power.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("图像没有有限的正能量")
    p = power[power > 0]/total
    return -(p*np.log(p)).sum()


def contrast(image):
    power = np.abs(image)**2
    return power.std()/power.mean()


def moving_image(rc, pos, x, y, speed):
    track = pos.copy()
    track[:, 0] -= speed*TIME
    return backproject(rc, track, x, y)
