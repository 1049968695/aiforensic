# -*- coding: utf-8 -*-
"""
fsig.py —— 取证信号特征提取器（纯 numpy + cv2，无 sklearn / scipy 依赖）

设计原则：
  1. 所有频谱类特征统一在 512x512 中心裁剪 + Hann 窗下计算，
     这样不同尺寸、不同来源的图可以直接比较，不会被图像大小带偏。
  2. 每个特征都尽量做成"形状"而非"绝对能量"，让亮度/对比度/曝光不起作用。
  3. 输出扁平的 dict，方便直接喂给任何分类器或写 CSV。

特征分四组：
  A. 频谱形状  —— AI 生成图的指纹主要埋在这里
  B. 噪声残差  —— 相机传感器噪声 vs 生成模型的平滑残差
  C. 压缩历史  —— JPEG 量化表、块效应、双压缩
  D. 通道关系  —— 生成模型对 RGB 三通道高频的处理常不自洽
"""

import numpy as np
import cv2
from PIL import Image

# ---------------------------------------------------------------- 全局缓存

_CROP = 512          # 频谱分析统一裁剪尺寸
_NB = 64             # 径向分箱数
_BINIDX = None       # 每个像素属于哪个径向 bin
_CNT = None          # 每个 bin 的像素个数
_FRAC = None         # 每个 bin 代表的归一化频率（0=直流，1=Nyquist）
_HANN = None


def _setup():
    """预计算极坐标分箱，只做一次。"""
    global _BINIDX, _CNT, _FRAC, _HANN
    if _BINIDX is not None:
        return
    N = _CROP
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float32)
    c = N / 2.0
    # 归一化半径：沿坐标轴方向 1.0 就是 Nyquist
    r = np.sqrt((yy - c) ** 2 + (xx - c) ** 2) / c
    idx = np.floor(r * _NB).astype(np.int32)
    idx[r > 1.0] = -1                      # 四个角超出 Nyquist，丢弃
    _BINIDX = idx
    flat = idx.ravel()
    _CNT = np.bincount(flat[flat >= 0], minlength=_NB).astype(np.float64)
    _CNT[_CNT == 0] = 1.0
    _FRAC = (np.arange(_NB) + 0.5) / _NB
    _HANN = np.outer(np.hanning(N), np.hanning(N)).astype(np.float32)


def _crop512(gray):
    """中心裁剪/缩放到 512，返回 float32。"""
    h, w = gray.shape
    if min(h, w) < _CROP:
        s = _CROP / min(h, w)
        gray = cv2.resize(gray, (int(round(w * s)), int(round(h * s))),
                          interpolation=cv2.INTER_CUBIC)
        h, w = gray.shape
    y0 = (h - _CROP) // 2
    x0 = (w - _CROP) // 2
    return gray[y0:y0 + _CROP, x0:x0 + _CROP].astype(np.float32)


def _power(gray):
    """返回 (加窗后的功率谱, 去均值后的加窗灰度)"""
    g = _crop512(gray)
    g = g - g.mean()
    g = g * _HANN
    F = np.fft.fftshift(np.fft.fft2(g))
    return (F.real ** 2 + F.imag ** 2), g


def _radial(P):
    """径向平均功率谱"""
    flat = P.ravel()
    s = np.bincount(_BINIDX.ravel()[_BINIDX.ravel() >= 0],
                    weights=flat[_BINIDX.ravel() >= 0], minlength=_NB)
    return s / _CNT


# ---------------------------------------------------------------- A. 频谱

def spec_features(gray):
    _setup()
    P, _ = _power(gray)
    prof = _radial(P)
    tot = prof.sum() + 1e-12
    out = {}

    # 归一化谱（消除总能量差异）
    pn = prof / tot

    # --- 高频能量占比：f > 0.5 Nyquist
    out["hf"] = float(pn[32:].sum())

    # --- 极高频占比：f > 0.85 Nyquist（真实相机在光学/AA 滤波后这里近乎死掉）
    out["uhf"] = float(pn[55:].sum())

    # --- Nyquist 抬升：最外圈相对于中频的比值。扩散模型常在这里"抬起来"
    mid = float(pn[22:32].mean()) + 1e-12
    out["nyq"] = float(pn[55:].mean() / mid)

    # --- 谱峰显著性：高频段是否存在"局部极大"（单调衰减 vs 翘尾）
    #     对 prof 做 7 点滑动中值当基线，看高频区最大超出倍数
    base = np.array([np.median(prof[max(0, i - 3):i + 4]) for i in range(_NB)])
    valid = slice(40, _NB)                 # f > 0.62 才看
    ratio = prof[valid] / (base[valid] + 1e-12)
    out["peak"] = float(ratio.max())
    out["peak_f"] = float(_FRAC[40:][int(ratio.argmax())])

    # --- 对数谱斜率：log P vs log f 线性拟合（f 在 1/32 ~ 1/2 之间）
    lo, hi = 2, 32
    x = np.log(_FRAC[lo:hi])
    y = np.log(prof[lo:hi] + 1e-12)
    A = np.vstack([x, np.ones_like(x)]).T
    sol, *_ = np.linalg.lstsq(A, y, rcond=None)
    out["slope"] = float(sol[0])

    # --- 谱平坦度（几何均值/算术均值），白噪声=1，自然图像很低
    seg = prof[4:48] + 1e-12
    out["flat"] = float(np.exp(np.log(seg).mean()) / seg.mean())

    return out


def grid_peak(gray, f0=0.125):
    """
    VAE 解码器 8x8 上采样网格检测。
    在 f=f0 处沿 fx、fy 两条轴线取窄带功率，和邻近背景比。
    真实图像没有这个周期性；扩散模型在未重压缩时有。
    """
    _setup()
    P, _ = _power(gray)
    N = _CROP
    c = N // 2
    k = int(round(f0 * c))                 # 对应的频域偏移量
    band = 2                               # ±2 像素窄带
    ring = 6                               # 背景环宽度

    def strip(horizontal):
        if horizontal:
            a = P[c - band:c + band + 1, c + k - band:c + k + 1]
            b = P[c - band:c + band + 1, c + k + band + 1:c + k + ring + 1]
            d = P[c - band:c + band + 1, c + k - ring - 1:c + k - band]
        else:
            a = P[c + k - band:c + k + band + 1, c - band:c + band + 1]
            b = P[c + k + band + 1:c + k + ring + 1, c - band:c + band + 1]
            d = P[c + k - ring - 1:c + k - band, c - band:c + band + 1]
        bg = np.concatenate([b.ravel(), d.ravel()])
        return a.mean() / (bg.mean() + 1e-12)

    return float(max(strip(True), strip(False)))


# ---------------------------------------------------------------- B. 噪声残差

def noise_features(gray):
    g = gray.astype(np.float32)
    med = cv2.medianBlur(gray.astype(np.uint8), 3).astype(np.float32)
    res = g - med
    out = {}

    # 稳健标准差（MAD），不受少量强边缘影响
    mad = np.median(np.abs(res - np.median(res)))
    out["noise"] = float(mad * 1.4826)

    # 残差峰度：自然噪声接近高斯（峰度 3），生成模型残差常更"瘦"或更"尖"
    r = res.ravel()
    m = r.mean()
    s = r.std() + 1e-9
    out["kurt"] = float(((r - m) ** 4).mean() / s ** 4)

    # 残差自相关：滞后 1/2/4/8 像素。周期网格会在这里露头
    def ac(lag, axis):
        if axis == 0:
            a, b = res[:-lag, :], res[lag:, :]
        else:
            a, b = res[:, :-lag], res[:, lag:]
        a = a - a.mean()
        b = b - b.mean()
        return float((a * b).mean() / (a.std() * b.std() + 1e-9))

    out["ac1"] = ac(1, 1)
    out["ac8"] = ac(8, 1)
    out["acv1"] = ac(1, 0)
    out["acv8"] = ac(8, 0)

    # 噪声的空间均匀性：把图切成 4x4 宫格，各自算 sigma，看离散程度。
    # 真实照片因纹理分布会有些起伏；过度平滑的生成图起伏反而小。
    h, w = gray.shape
    sig = []
    for i in range(4):
        for j in range(4):
            blk = res[i * h // 4:(i + 1) * h // 4, j * w // 4:(j + 1) * w // 4]
            sig.append(np.median(np.abs(blk - np.median(blk))) * 1.4826)
    sig = np.array(sig)
    out["noise_cv"] = float(sig.std() / (sig.mean() + 1e-9))

    # 低分位底噪：纯色/插画类图像会让全局 MAD 直接归零，
    # 取各块 sigma 的 20% 分位当"最干净区域"的噪声水平，避免退化。
    out["noise_lo"] = float(np.percentile(sig, 20))

    return out


# ---------------------------------------------------------------- C. 压缩

def jpeg_features(path, gray):
    out = {"dqs": 0.0, "dqt_n": 0, "blk": 0.0}

    try:
        im = Image.open(path)
        if im.format == "JPEG":
            q = im.quantization
            if q:
                # 亮度表前 20 个（低频）均值：越小质量越高
                vals = q.get(0, [])
                out["dqs"] = float(np.mean(vals[:20])) if vals else 0.0
                out["dqt_n"] = len(q)
    except Exception:
        pass

    # 块效应强度：8x8 边界处的跳变 / 块内跳变。
    # 注意：必须在原始分辨率上算，缩放会打乱 8 像素网格相位。
    g = gray.astype(np.float32)
    dh = np.abs(np.diff(g, axis=1))
    dv = np.abs(np.diff(g, axis=0))
    bh = dh[:, 7::8].mean() if dh.shape[1] > 8 else 0.0
    ih = np.delete(dh, np.s_[7::8], axis=1).mean() if dh.shape[1] > 16 else 1.0
    bv = dv[7::8, :].mean() if dv.shape[0] > 8 else 0.0
    iv = np.delete(dv, np.s_[7::8], axis=0).mean() if dv.shape[0] > 16 else 1.0
    out["blk"] = float((bh / (ih + 1e-9) + bv / (iv + 1e-9)) / 2)
    return out


# ---------------------------------------------------------------- D. 通道

def channel_features(rgb):
    """三通道高频相关性。生成模型常让三通道共享同一份高频结构。"""
    out = {}
    hf = []
    for c in range(3):
        ch = rgb[:, :, c].astype(np.float32)
        blur = cv2.GaussianBlur(ch, (0, 0), 1.2)
        hf.append(ch - blur)
    def cor(a, b):
        a = a.ravel(); b = b.ravel()
        a = a - a.mean(); b = b - b.mean()
        return float((a * b).mean() / (a.std() * b.std() + 1e-9))
    out["rg"] = cor(hf[0], hf[1])
    out["gb"] = cor(hf[1], hf[2])
    out["rb"] = cor(hf[0], hf[2])
    # 各通道噪声强度是否一致（生成模型常完全一致）
    sg = [float(np.std(x)) for x in hf]
    out["ch_sig_cv"] = float(np.std(sg) / (np.mean(sg) + 1e-9))
    return out


# ---------------------------------------------------------------- 总入口

def extract(path):
    im = Image.open(path)
    im = im.convert("RGB")
    rgb = np.asarray(im, dtype=np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    f = {}
    f.update(spec_features(gray))
    f["grid8"] = grid_peak(gray, 0.125)
    f["grid16"] = grid_peak(gray, 0.0625)
    f.update(noise_features(gray))
    f.update(jpeg_features(path, gray))
    f.update(channel_features(rgb))

    # 派生：噪声归一化后的高频（把"整体模糊"和"缺高频"分开）
    nb = max(f["noise_lo"], 0.05)          # 底噪下限，避免除零爆表
    f["hf_per_noise"] = f["hf"] / nb
    f["uhf_x_noise"] = f["uhf"] * f["noise_lo"]
    return f


KEYS = ["hf", "uhf", "nyq", "peak", "peak_f", "slope", "flat",
        "grid8", "grid16", "noise", "noise_lo", "kurt",
        "ac1", "ac8", "acv1", "acv8",
        "noise_cv", "dqs", "dqt_n", "blk", "rg", "gb", "rb", "ch_sig_cv",
        "hf_per_noise", "uhf_x_noise"]


if __name__ == "__main__":
    import sys
    p = sys.argv[1]
    r = extract(p)
    for k in KEYS:
        print("%-14s %10.5f" % (k, r[k]))
