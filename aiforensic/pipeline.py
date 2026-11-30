# -*- coding: utf-8 -*-
"""
aiforensic.py —— AI 生成图 / 图像篡改 取证分析器

用法:
    python aiforensic.py 图片1 [图片2 ...]
    python aiforensic.py samples/*.jpg -o out/report.html
    python aiforensic.py 图.jpg --no-hf      # 跳过学习型模型（快，但判 AI 只剩旁证）
    python aiforensic.py 图.jpg --no-tf      # 跳过 TruFor

分层，分数分开报，不合成单一"可疑度"：
    0. 学习型检测器      SigLIP + Swin 几何均值 —— 唯一在回答"是不是 AI 生成"的一层
    1. 元数据审计        EXIF / XMP / PNG 文本块 / JPEG 量化表 —— 唯一能出"铁证"的一层
    2. 平坦区噪声 / 频谱  只能说明"有没有被加工过"（上采样、重压缩、降噪抹平），
                        不能说明来源。为什么，见报告末尾的放大实验。
    3. TruFor 像素级定位  改在哪儿（判"改没改过"，不判"是不是 AI"）
    4. JPEG 网格 / ELA   局部压缩历史是否与全图一致
    5. 复制-移动检测     SIFT 匹配 + 位移聚类 + 像素块 NCC 复核

依赖: numpy, pillow, opencv-python-headless
学习型检测器另需一套带 transformers 的解释器，缺失时自动跳过。
"""

import base64
import atexit
import io
import json
import math
import os
import subprocess
import sys
import threading

import cv2
import numpy as np
from PIL import Image

from .config import CALIB, HF_PY, MAX_SIDE, REPO, RUNS

B = 8                    # 统一用 8x8 网格（与 JPEG 块对齐）

# 学习型检测器要用另一套解释器（本环境装了 timm 给 TruFor 用，没装 transformers）。
# 两套依赖互相冲突，所以用子进程隔开，不往主环境塞包。
# 用 -m 模块方式启动，子进程的 cwd 必须是仓库根，否则找不到 aiforensic 包。
HF_CMD = [HF_PY, "-m", "aiforensic.fusion"]
_HF_PROC = None          # 常驻 worker 进程句柄（见 try_hf_ai）


# ------------------------------------------------------------------ 基础

def load(path):
    im = Image.open(path)
    im.load()
    rgb = im.convert("RGB")
    w, h = rgb.size
    sc = 1.0
    if max(w, h) > MAX_SIDE:
        sc = MAX_SIDE / max(w, h)
        rgb = rgb.resize((int(w * sc), int(h * sc)), Image.LANCZOS)
    return im, np.asarray(rgb, dtype=np.uint8), sc


def gray_of(a):
    return cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)


def b64(arr, max_w=680):
    if arr.ndim == 3 and arr.shape[2] == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    im = Image.fromarray(arr)
    if im.width > max_w:
        im = im.resize((max_w, int(im.height * max_w / im.width)), Image.LANCZOS)
    buf = io.BytesIO()
    try:
        # 注意：不要用 optimize=True —— 大图会触发 libjpeg 的
        # "Suspension not allowed here / broken data stream"
        im.save(buf, "JPEG", quality=85, subsampling=0)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    except Exception:
        buf = io.BytesIO()
        im.save(buf, "PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def heat(a):
    u8 = (np.clip(a, 0, 1) * 255).astype(np.uint8)
    return cv2.applyColorMap(u8, cv2.COLORMAP_JET)


def blocks(a, bs=B):
    """二维图 → 按 bs 取块均值"""
    h, w = a.shape
    gh, gw = max(1, h // bs), max(1, w // bs)
    v = a[:gh * bs, :gw * bs].reshape(gh, bs, gw, bs).mean(axis=(1, 3))
    return v.astype(np.float32), gh, gw


def resid_z(y, X):
    y = np.asarray(y, np.float64).ravel()
    A = np.c_[np.asarray(X, np.float64), np.ones(len(y))]
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    r = y - A @ coef
    med = np.median(r)
    return (r - med) / (1.4826 * np.median(np.abs(r - med)) + 1e-6)


# ------------------------------------------------------------------ 1 元数据

EDIT_SOFT = ["photoshop", "gimp", "lightroom", "snapseed", "picsart", "facetune",
             "pixelmator", "affinity", "darktable", "capture one", "luminar",
             "meitu", "美图", "泼辣", "美颜", "photoscape", "paint.net", "kirara",
             "waifu2x", "remini", "topaz"]
AI_KEYS = ["stable diffusion", "comfyui", "novelai", "midjourney", "dall-e", "dall·e",
           "flux.1", "invokeai", "automatic1111", "adobe firefly", "krea", "seedream",
           "seededit", "即梦", "文心一格", "leonardo.ai", "runway", "nano banana"]


def png_text(path):
    out = {}
    try:
        with open(path, "rb") as f:
            if f.read(8) != b"\x89PNG\r\n\x1a\n":
                return out
            while True:
                head = f.read(8)
                if len(head) < 8:
                    break
                ln = int.from_bytes(head[:4], "big")
                typ, data = head[4:8], f.read(ln)
                f.read(4)
                if typ in (b"tEXt", b"iTXt", b"zTXt"):
                    k, _, v = data.partition(b"\x00")
                    out[k.decode("latin-1", "ignore")] = v[:300].decode("utf-8", "ignore").strip("\x00 ")
                if typ == b"IEND":
                    break
    except Exception:
        pass
    return out


def meta_audit(path, im):
    rows, findings = [], []
    hard_ai = hard_edit = False
    rows.append(("格式 / 模式", f"{im.format or '?'} / {im.mode}"))
    rows.append(("文件大小", f"{os.path.getsize(path)/1024:.0f} KB"))

    ex = {}
    try:
        e = im.getexif()
        for k, v in e.items():
            ex[k] = v
        for ifd in (0x8769, 0x8825):
            try:
                for k, v in e.get_ifd(ifd).items():
                    ex[k] = v
            except Exception:
                pass
    except Exception:
        pass

    names = {0x010F: "Make 厂商", 0x0110: "Model 机型", 0x0131: "Software 软件",
             0x0132: "DateTime", 0x9003: "DateTimeOriginal", 0x829A: "ExposureTime",
             0x829D: "FNumber", 0x8827: "ISO", 0x920A: "FocalLength",
             0xA434: "LensModel"}
    for k, n in names.items():
        if ex.get(k) not in (None, ""):
            rows.append((n, str(ex[k])[:120]))

    # 相机特征不只靠厂商/机型。实测一批百度网盘下载的 HONOR 原图（3072×4096，
    # 1.9~4.7MB），Make/Model 被隐私清洗删得干干净净，但 ApertureValue=1.92、
    # ExposureTime、ShutterSpeedValue、MeteringMode、DateTimeOriginal 全在 ——
    # 只认厂商机型的话，这种真原图会被判成「没有相机 EXIF」，白丢 25 分的折扣，
    # 还会在报告里误导用户。
    # 曝光类标签是拍摄时写进文件的，编辑软件一般不伪造，比厂商名更难造假。
    cam_shot = [k for k in (0x829A, 0x829D, 0x9201, 0x9202, 0x9207, 0x920A, 0x8827)
                if ex.get(k) not in (None, "", 0)]
    has_make = bool(ex.get(0x010F) or ex.get(0x0110))
    camera = (has_make and len(cam_shot) >= 1) or len(cam_shot) >= 3
    if camera:
        findings.append(("info", "存在完整相机 EXIF（厂商/机型/曝光参数），符合实拍特征"))
    elif cam_shot and not has_make:
        findings.append(("info", "有拍摄参数但缺厂商/机型（常见于隐私清洗后的原图），"
                                 "仍按实拍处理"))

    sw = str(ex.get(0x0131, "")).lower()
    if sw:
        if any(k in sw for k in AI_KEYS):
            hard_ai = True
            findings.append(("high", f"EXIF Software 直接暴露生成工具：{ex.get(0x0131)}"))
        elif any(k in sw for k in EDIT_SOFT):
            hard_edit = True
            findings.append(("high", f"EXIF Software 记录编辑软件：{ex.get(0x0131)}（文件被它保存过）"))

    for k, v in png_text(path).items():
        rows.append((f"PNG:{k}", v[:120]))
        low = (k + " " + v).lower()
        if any(a in low for a in AI_KEYS + ["parameters", "negative prompt", "sampler", "steps:"]):
            hard_ai = True
            findings.append(("high", f"PNG 文本块 {k} 内嵌生成参数/提示词 —— AI 生成的直接证据"))
        if any(a in low for a in EDIT_SOFT):
            hard_edit = True

    try:
        with open(path, "rb") as f:
            head = f.read(400000).lower()
        for kw, tag, is_ai in ((b"adobe photoshop", "Photoshop", 0),
                               (b"crs:", "Camera Raw 编辑记录", 0),
                               (b"gimp", "GIMP", 0),
                               (b"stable diffusion", "Stable Diffusion", 1),
                               (b"comfyui", "ComfyUI", 1),
                               (b"midjourney", "Midjourney", 1)):
            if kw in head:
                if is_ai:
                    hard_ai = True
                    findings.append(("high", f"文件内嵌标记 {tag}，指向 AI 生成"))
                else:
                    hard_edit = True
                    findings.append(("high", f"文件内嵌标记 {tag}，指向图像编辑软件"))
    except Exception:
        pass

    # EXIF 里记的原始尺寸和实际像素对不上 —— 说明图被缩放过之后重新存了一遍，
    # 但写入方没更新这两个字段。微信普通发送就是这么干的：实测一批 HONOR 手机
    # 原图 3072×4096，发出来变成 1920×2560，EXIF 里还写着 3072×4096，比例 0.625。
    # 只展示、不计分：相机固件写错、裁剪、旋转都可能造成类似结果，单独当证据不够。
    ew, eh = ex.get(0x0100), ex.get(0x0101)
    if ew and eh:
        pw, ph = im.size
        cands = []
        for a, b in ((ew, eh), (eh, ew)):
            if a and b:
                rx, ry = pw / float(a), ph / float(b)
                if abs(rx - ry) < 0.02:
                    cands.append((rx + ry) / 2)
        if cands:
            r = cands[0]
            if abs(r - 1.0) > 0.02:
                findings.append(("mid",
                    f"EXIF 声明原始尺寸 {ew}×{eh}，实际像素 {pw}×{ph} —— "
                    f"图像被缩放到约 {r:.3f} 倍后又重存了一遍（缩放比例不是 1）"))

    qt = getattr(im, "quantization", None)
    if qt:
        if len(qt) >= 2 and qt.get(0) == qt.get(1):
            findings.append(("mid", "亮度/色度量化表完全相同，不符合相机编码器特征，更像通用编码器导出"))
        rows.append(("量化表首行", str((qt.get(0) or [])[:10])))
    else:
        findings.append(("info", "无 JPEG 量化表（PNG/无损重编码）"))

    if not camera and im.format == "JPEG":
        findings.append(("low", "缺少相机 EXIF：可能只是社交平台转存时被剥离，不能单独当结论"))
    return rows, findings, hard_ai, hard_edit, camera


# ------------------------------------------------------------------ 2-3 AI 信号

def noise_estimate(gray):
    """块级噪声残差（中值滤波残差）——注意：JPEG 压缩本身也会产生残差，
    所以它测的是"图像里有没有噪声"，不是严格的传感器噪声。"""
    res = gray.astype(np.float32) - cv2.medianBlur(gray, 3).astype(np.float32)
    b, _, _ = blocks(np.abs(res))
    return float(b.mean())


def spectrum(gray):
    g = gray.astype(np.float32) / 255.0
    h, w = g.shape
    F = np.fft.fftshift(np.fft.fft2(g * np.outer(np.hanning(h), np.hanning(w))))
    P = np.abs(F) ** 2
    P /= (P.max() + 1e-12)
    cy, cx = h // 2, w // 2
    y, x = np.indices((h, w))
    r = np.sqrt((y - cy) ** 2 + (x - cx) ** 2) / (min(h, w) / 2.0)
    nb = 100
    idx = np.clip((r * nb).astype(np.int32), 0, nb)
    prof = np.bincount(idx.ravel(), weights=P.ravel(), minlength=nb + 1)
    prof /= (np.bincount(idx.ravel(), minlength=nb + 1) + 1e-9)
    f = np.arange(nb + 1) / nb
    m = (f >= 0.08) & (f <= 0.45)
    slope = float(np.polyfit(np.log10(f[m]), np.log10(prof[m] + 1e-12), 1)[0]) if m.sum() > 5 else 0.0
    lo = prof[(f > 0.08) & (f <= 0.18)].mean()
    hi = prof[(f > 0.38) & (f <= 0.48)].mean()
    lm = np.log10(P + 1e-12)
    vis = (np.clip((lm - lm.min()) / (np.ptp(lm) + 1e-9), 0, 1) ** 0.45 * 255).astype(np.uint8)
    return {"slope": slope, "hf": float(hi / (lo + 1e-12)), "vis": vis}


# ------------------------------------------------------------------ 4 JPEG 网格

def blockiness(gray):
    """每 8x8 单元：块边界梯度 / 块内梯度。对齐 JPEG 该值 >1；相位错位会掉下来"""
    g = gray.astype(np.float32)
    h, w = g.shape
    gh, gw = h // 8, w // 8
    dh = np.abs(np.diff(g[:, :gw * 8], axis=1))
    dv = np.abs(np.diff(g[:gh * 8, :], axis=0))
    dh = np.pad(dh, ((0, 0), (0, 1)))[:gh * 8].reshape(gh, 8, gw, 8)
    dv = np.pad(dv, ((0, 1), (0, 0)))[:, :gw * 8].reshape(gh, 8, gw, 8)
    Bh = dh[:, :, :, 7].mean(axis=1) + dv[:, 7, :, :].mean(axis=-1)
    Ih = dh[:, :, :, 1:7].mean(axis=(1, 3)) + dv[:, 1:7, :, :].mean(axis=(1, 3))
    Bs = cv2.boxFilter(Bh, -1, (5, 5), normalize=False)
    Is = cv2.boxFilter(Ih, -1, (5, 5), normalize=False)
    return Bs / (Is + 1.0), gh, gw


def dct_mat(n=8):
    k = np.arange(n)[:, None]
    x = np.arange(n)[None, :]
    D = np.cos(np.pi * (2 * x + 1) * k / (2 * n)) * math.sqrt(2.0 / n)
    D[0] /= math.sqrt(2)
    return D


def double_jpeg(gray):
    """DCT 系数的 AC 分量直方图若呈周期性梳齿，说明被量化过两次"""
    h, w = gray.shape
    gh, gw = h // 8, w // 8
    if gh < 16 or gw < 16:
        return 0.0, 0
    bl = gray[:gh * 8, :gw * 8].reshape(gh, 8, gw, 8).transpose(0, 2, 1, 3)
    bl = bl.astype(np.float32) - 128.0
    D = dct_mat(8)
    C = np.einsum("ij,abjk,lk->abil", D, bl, D)
    coef = np.concatenate([C[:, :, 0, 1].ravel(), C[:, :, 1, 0].ravel()])
    coef = coef[np.abs(coef) <= 40]
    if coef.size < 2000:
        return 0.0, 0
    hist, _ = np.histogram(coef, bins=81, range=(-40.5, 40.5))
    hist = hist.astype(np.float64)
    hh = hist - hist.mean()
    if not np.any(hh):
        return 0.0, 0
    F = np.abs(np.fft.rfft(hh))
    F[0] = 0
    band = F[3:13]
    if band.size == 0:
        return 0.0, 0
    i = int(np.argmax(band))
    return float(band[i] / (np.median(F[2:]) + 1e-9)), i + 3


# ------------------------------------------------------------------ 5 ELA

def ela(rgb, q=90):
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "JPEG", quality=q, subsampling=0)
    buf.seek(0)
    rec = np.asarray(Image.open(buf).convert("RGB"), np.float32)
    return np.abs(rgb.astype(np.float32) - rec).mean(axis=2)


# ------------------------------------------------------------------ 6 复制-移动

def _ncc(a, b):
    a = a - a.mean()
    b = b - b.mean()
    d = math.sqrt(float((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / d) if d > 1e-6 else 0.0


def copy_move(gray, min_n=10):
    """SIFT 自匹配 + 比值检验 + 位移聚类 + NCC 复核。
    关键在于比值检验：真复制的那一对描述子距离≈0，而"长得像"的干扰对第二近邻也很近，
    两者相除就能把干扰筛掉。"""
    sift = cv2.SIFT_create(nfeatures=0, contrastThreshold=0.01)
    kp, des = sift.detectAndCompute(gray, None)
    if des is None or len(kp) < 20:
        return []
    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(des, des, k=6)
    h, w = gray.shape
    pairs, used, r = [], set(), 8

    for row in knn:
        ms = [m for m in row if m.queryIdx != m.trainIdx]
        if len(ms) < 2:
            continue
        best, second = ms[0], ms[1]
        if best.distance > 0.8 * second.distance:      # 比值检验
            continue
        if best.distance > 120 or best.queryIdx in used:
            continue
        x1, y1 = kp[best.queryIdx].pt
        x2, y2 = kp[best.trainIdx].pt
        if (x1 - x2) ** 2 + (y1 - y2) ** 2 < 50 ** 2:
            continue
        ix1, iy1 = int(round(x1)), int(round(y1))
        ix2, iy2 = int(round(x2)), int(round(y2))
        if not (r <= ix1 <= w - r - 1 and r <= iy1 <= h - r - 1 and
                r <= ix2 <= w - r - 1 and r <= iy2 <= h - r - 1):
            continue
        pa = gray[iy1 - r:iy1 + r + 1, ix1 - r:ix1 + r + 1].astype(np.float32)
        pb = gray[iy2 - r:iy2 + r + 1, ix2 - r:ix2 + r + 1].astype(np.float32)
        if pa.std() < 3:                               # 纯平区域不可信
            continue
        if _ncc(pa, pb) < 0.92:                        # 像素级复核
            continue
        used.add(best.queryIdx)
        pairs.append(((x1, y1), (x2, y2), best.distance))

    if len(pairs) < min_n:
        return []

    off = np.array([[p2[0] - p1[0], p2[1] - p1[1]] for p1, p2, _ in pairs])
    keys = np.stack([np.round(off[:, 0] / 12), np.round(off[:, 1] / 12)], axis=1)
    uniq, inv, cnt = np.unique(keys, axis=0, return_inverse=True, return_counts=True)

    out = []
    for ci in np.argsort(-cnt):
        if cnt[ci] < min_n:
            break
        sel = np.where(inv == ci)[0]
        src = np.array([pairs[i][0] for i in sel])
        dst = np.array([pairs[i][1] for i in sel])
        dx, dy = float(off[sel, 0].mean()), float(off[sel, 1].mean())
        if max(src.std(0).max(), dst.std(0).max()) < 12:
            continue
        if any(abs(dx + o["off"][0]) < 25 and abs(dy + o["off"][1]) < 25 for o in out):
            continue                                   # 镜像位移 = 同一处克隆的反向描述
        out.append({"n": int(cnt[ci]), "src": src, "dst": dst, "off": (dx, dy)})
        if len(out) >= 3:
            break
    return out


# ------------------------------------------------------------------ 融合定位

def anomaly_map(gray, ela_map, blk):
    """输出"异常度热图"，用于人工复核。
    热图只是旁证：传统块级统计在同一机位、同一画质的拼接上区分度不够
    （纹理本身就会抬高 ELA 和噪声），所以真正的定位交给 TruFor，这里不擅自给框。"""
    ela_b, gh, gw = blocks(ela_map)
    res = gray.astype(np.float32) - cv2.medianBlur(gray, 3).astype(np.float32)
    nz_b, _, _ = blocks(np.abs(res))
    # 纹理强度与亮度必须分开算：ELA / 噪声都跟这两个量强相关，不剥离就会互相污染
    tex_b, _, _ = blocks(np.abs(cv2.Laplacian(gray, cv2.CV_32F)))
    lum_b, _, _ = blocks(gray.astype(np.float32))

    ze = np.abs(resid_z(ela_b, np.c_[tex_b.ravel(), lum_b.ravel()])).reshape(gh, gw)
    zn = np.abs(resid_z(nz_b, np.c_[lum_b.ravel(), tex_b.ravel()])).reshape(gh, gw)
    med = np.median(blk)
    mad = np.median(np.abs(blk - med)) + 1e-6
    zb = np.clip((med - blk) / (1.4826 * mad), 0, None)

    score = 0.45 * np.clip(zb / 2.5, 0, 1) + 0.30 * np.clip(ze / 4.0, 0, 1) + \
            0.25 * np.clip(zn / 4.0, 0, 1)
    score = cv2.boxFilter(score.astype(np.float32), -1, (3, 3))
    return score, ze, zn


# ------------------------------------------------------------------ TruFor（可选）

def try_trufor(rgb):
    """调用 TruFor 做像素级篡改定位。没装/没权重就返回 None，不影响其他信号。"""
    try:
        from .trufor import predict
    except Exception as e:
        # 导入失败必须说出来。这里曾经是裸 except 直接返回 None，
        # 结果缺 yacs 时整条 TruFor 静默消失，报告只显示「TruFor=关」，
        # 看上去像「没启用」而不是「装漏了」，排查了很久。
        print(f"\n    [TruFor 不可用] 导入失败 {type(e).__name__}: {e}\n    ", end="")
        return None
    try:
        return predict(rgb)
    except Exception as e:
        print(f"\n    [TruFor 跳过] {type(e).__name__}: {e}\n    ", end="")
        return None


def trufor_boxes(m, score, min_area=0.004, min_prob=0.75):
    """从概率图里抠出连通的可疑区域。
    整图分数 < 0.5 时不给框 —— 此时概率图上的零散高值多是平滑天空之类的噪声，
    给框只会误导。"""
    if score < 0.5:
        return []
    mask = (m > 0.5).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, 8)
    h, w = m.shape
    out = []
    for i in range(1, n):
        x, y, ww, hh, a = st[i]
        if a < min_area * h * w or ww < 12 or hh < 12:
            continue
        mean_p = float(m[lab == i].mean())
        if mean_p < min_prob:
            continue
        out.append({"box": (int(x), int(y), int(x + ww), int(y + hh)),
                    "area": float(a) / (h * w), "prob": mean_p})
    out.sort(key=lambda b: -b["area"])
    return out[:4]


# ------------------------------------------------------------------ 主流程

def try_hf_ai(path, timeout=240):
    """
    调用学习型检测器（SigLIP + Swin 几何均值融合）。

    为什么要开子进程：主环境装了 timm 给 TruFor 用，没装 transformers；
    另一套环境反过来。两个包在当前版本下装不到一起，所以用进程隔离。

    返回 None 表示没启用（解释器或模型文件缺失），此时主流程照常跑，
    只是少一路证据 —— 不能因为这一路失败就让整份报告出不来。

    性能：两个模型合计 686MB，加载一次约 8 秒。如果一图一进程，10 张图白烧
    80 秒。所以这里养一个常驻 worker（fuse_ai.py --serve），父进程复用，
    只有第一张图付加载成本。worker 挂掉或超时就杀掉重建，并退回一次性调用。
    """
    if not os.path.isfile(HF_PY):
        return None

    ap = os.path.abspath(path)

    # 先试常驻 worker
    p = _hf_worker()
    if p is not None:
        try:
            p.stdin.write(ap + "\n")
            p.stdin.flush()
            line = _readline(p, timeout)
            if line:
                r = json.loads(line)
                if r.get("ok"):
                    return r
            else:
                _kill_worker()
        except Exception:
            _kill_worker()

    # 退回一次性调用（也能兜住 worker 起不来的情况）
    try:
        r = subprocess.run(
            HF_CMD + ["--json", ap], cwd=str(REPO),
            capture_output=True, text=True, timeout=timeout,
            encoding="utf-8", errors="replace")
        if r.returncode != 0:
            return None
        for line in reversed(r.stdout.strip().splitlines()):
            line = line.strip()
            if line.startswith("["):
                arr = json.loads(line)
                if arr and arr[0].get("ok"):
                    return arr[0]
        return None
    except Exception:
        return None


def _hf_worker():
    """懒启动常驻 worker；已存在且活着就复用。"""
    global _HF_PROC
    if _HF_PROC is not None and _HF_PROC.poll() is None:
        return _HF_PROC
    try:
        _HF_PROC = subprocess.Popen(
            HF_CMD + ["--serve"], cwd=str(REPO),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True, encoding="utf-8", errors="replace", bufsize=1)
    except Exception:
        _HF_PROC = None
    return _HF_PROC


def _readline(p, timeout):
    """带超时的读一行。Windows 上管道不支持 select，用线程兜。"""
    box = {}

    def rd():
        try:
            box["line"] = p.stdout.readline()
        except Exception as e:
            box["err"] = str(e)

    t = threading.Thread(target=rd, daemon=True)
    t.start()
    t.join(timeout)
    return box.get("line")


def _kill_worker():
    global _HF_PROC
    if _HF_PROC is None:
        return
    try:
        _HF_PROC.kill()
    except Exception:
        pass
    _HF_PROC = None


def _shutdown_worker():
    global _HF_PROC
    if _HF_PROC is None:
        return
    try:
        _HF_PROC.stdin.write("__quit__\n")
        _HF_PROC.stdin.flush()
        _HF_PROC.wait(timeout=5)
    except Exception:
        pass
    _kill_worker()


atexit.register(_shutdown_worker)


def analyze(path, use_trufor=True, use_hf=True):
    im, rgb, sc = load(path)
    gray = gray_of(rgb)
    H, W = gray.shape

    mrows, finds, hard_ai, hard_edit, camera = meta_audit(path, im)
    emap = ela(rgb)
    mean_n = noise_estimate(gray)
    spec = spectrum(gray)
    # 块效应必须在原始分辨率上算。load() 会把长边 >MAX_SIDE 的图用 LANCZOS
    # 缩下来，缩放会把 JPEG 的 8×8 网格相位彻底打乱，块效应直接退化成噪声
    # （实测：4000×3000 的图缩到 1400 后，块效应从 1.4 掉到 0.98）。
    # 但 anomaly_map 需要一张与缩放后灰度对齐的块级图，所以这里算两份：
    #   blk_med -> 原始分辨率的中位数，用于展示和判断
    #   blk     -> 缩放后的块级图，只喂给热图
    if sc != 1.0:
        g_full = np.asarray(im.convert("L"), dtype=np.uint8)
        blk_full, _, _ = blockiness(g_full)
        blk_med = float(np.median(blk_full))
        blk, _, _ = blockiness(gray)
        del g_full, blk_full
    else:
        blk, _, _ = blockiness(gray)
        blk_med = float(np.median(blk))
    clusters = copy_move(gray)
    score_map, _, zn = anomaly_map(gray, emap, blk)
    dqs, dqp = double_jpeg(gray)
    tf = try_trufor(rgb) if use_trufor else None
    tf_boxes = trufor_boxes(tf["map"], tf["score"]) if tf else []
    # 注意变量名：下面 AI 评分段里有 nz, hf, sl = ...，会把 hf 覆盖成浮点数，
    # 所以学习型结果这里叫 hf_det，别复用 hf。
    hf_det = try_hf_ai(path) if use_hf else None

    # ---------------- AI 评分
    ai, why = 0, []
    if hard_ai:
        ai += 40
        why.append("元数据/文件结构里带生成工具标记")
    # 噪声与大高频必须【同时】极低，才算 AI 证据。
    #
    # 这条规则是被真实数据逼出来的，两轮踩坑：
    # 第一轮（CocoGlide 512 张真图）：只要图里有大面积散景/天空/虚化，高频比就掉到
    #   0.007~0.030、谱线斜率掉到 -2.7~-3.9，和扩散模型生成图数值重叠 —— 但它们的
    #   噪声残差是 2~9。当时加了「噪声低才认频谱」的门控，误报从 22.5% 降到 0。
    # 第二轮（41 张微信处理过的真实照片）：**门控被绕过了** —— 微信重编码 + 缩放到
    #   0.625 倍，噪声和高频被一起压下去，噪声 σ 掉到 0.17~1.1、高频比掉到 0.016~0.05，
    #   9 张（22%）被判成 AI，其中 3 张还进了「高度疑似」63 分。
    #
    # 所以判据从「分开加分」改成「联合门槛」，实测分布：
    #   真·AI 生成    : noise 0.36~0.43,  hf 0.0105~0.0118
    #   微信压缩的真图: noise 0.17~2.2,   hf 0.0161~0.0500
    #   手机原图      : noise 0.60~6.08,  hf 0.0194~0.0900（n=8，中位 1.15 / 0.0442）
    # 注意第三行：现代手机的降噪比想象中强得多，原图噪声中位数只有 1.15，
    # 最低的两张到了 0.60/0.0194 —— 离 AI 的 0.43/0.0118 已经不远。
    # 所以中档门槛比第一版收紧了一档（1.0/0.020 → 0.8/0.018），避免把这两张原图
    # 判成「倾向 AI」。
    nz, hf, sl = mean_n, spec["hf"], spec["slope"]
    strength = 0
    if nz < 0.50 and hf < 0.015:
        strength = 55
        why.append(f"噪声残差 σ={nz:.2f} 且高频比仅 {hf:.4f} —— 两项同时极低，"
                   f"符合扩散模型缺传感器噪声的特征（实拍通常 σ>2、高频比约 0.10）")
    elif nz < 0.80 and hf < 0.018:
        strength = 25
        why.append(f"噪声 σ={nz:.2f}、高频比 {hf:.4f} 都偏低，倾向 AI，但不足以定性")
    elif nz < 1.60 and hf < 0.030:
        strength = 12
        why.append(f"噪声 σ={nz:.2f}、高频比 {hf:.4f} 略低，可能是生成，"
                   f"也可能是社交平台压缩所致 —— 单凭这两项不能定论")
    if strength:
        ai += strength
        # 谱斜率只在强档才叠加。它和「高频比低」是同一件事的两种度量，
        # 同样会被压缩带偏；中档本来就不确定，再叠一个弱证据就冲过判定线了
        # （实测：有张微信压缩的雪景照靠 25+8=33 被误判成 AI）。
        if sl < -2.6 and strength >= 55:
            ai += 8
            why.append(f"功率谱斜率 {sl:.2f}，衰减快于真实照片（约 -1.8）")
    elif nz < 0.8:
        why.append(f"噪声 σ={nz:.2f} 很低，但高频比 {hf:.4f} 仍正常 —— "
                   f"更像被重压缩/降噪抹平，不是生成图")
    elif hf < 0.030:
        why.append(f"高频比 {hf:.4f} 偏低，但噪声 σ={nz:.2f} 正常 —— "
                   f"更像大面积散景/天空/虚化，不是生成图")
    if min(H, W) in (512, 768, 1024, 1536) and abs(H - W) <= 64:
        ai += 5
        why.append(f"尺寸 {W}×{H} 属于扩散模型典型档位")
    if camera:
        ai = max(0, ai - 25)
        why.append("存在完整相机 EXIF，显著降低 AI 可能性")
    ai = int(min(97, ai))

    # ---------------- 篡改评分
    tp, twhy, tech = 0, [], []
    if hard_edit:
        tp += 20
        twhy.append("元数据记录了编辑软件")
        tech.append(("元数据痕迹", "文件被 Photoshop / GIMP / 美图 等工具保存过，EXIF 或 XMP 里留有软件签名。"
                                  "这是最硬的一层证据，但只能说明用什么软件存过，不能定位改了什么。"))
    tf_pts = 0
    if tf:
        s_tf = float(tf["score"])
        # TruFor 输出的是概率，不是三档标签。原来硬卡成 42/24/0 三档，
        # 实测在 CocoGlide（40 真 + 40 假）上把召回压到 22%：真图最高 0.48，
        # 篡改图中位数只有 0.43，绝大多数落在「0 分」那一档，信息全丢了。
        # 改成连续映射，锚点来自这组真实评测：
        #   0.30 -> 0     真图分布的上沿之外
        #   0.50 -> 28    刚好压到「存在编辑痕迹」判定线上
        #   0.85 -> 50    几乎确定
        if s_tf <= 0.30:
            tf_pts = 0
        elif s_tf <= 0.50:
            tf_pts = int(round(28 * (s_tf - 0.30) / 0.20))
        else:
            tf_pts = int(round(28 + 22 * min(1.0, (s_tf - 0.50) / 0.35)))
        if tf_pts > 0:
            tp += tf_pts
            twhy.append(f"TruFor 整图篡改概率 {s_tf:.3f}（贡献 {tf_pts} 分）")
        if s_tf >= 0.50:
            nb = len(tf_boxes)
            loc = (f"并在图上框出 {nb} 处高概率区域" if nb
                   else "但高概率像素没有连成足够大的区域（可能是小幅局部修改）")
            tech.append(("像素级定位（TruFor）",
                         f"TruFor 给出整图篡改概率 {s_tf:.3f}，{loc}。"
                         f"它同时看 RGB 语义和 Noiseprint++ 噪声指纹，"
                         f"能区分「这块像素的压缩历史与周围不同」，所以对贴图、局部重绘最敏感。"))
        else:
            twhy.append(f"TruFor 没看到足够强的局部篡改证据（score {s_tf:.3f}）")
    if clusters:
        tp += min(50, 30 * len(clusters))
        twhy.append(f"{len(clusters)} 组复制-移动匹配（{clusters[0]['n']} 对特征点）")
        dx, dy = clusters[0]["off"]
        tech.append(("复制-移动（图章克隆）",
                     f"同一片像素被搬到了另一处，位移约 ({dx:+.0f}, {dy:+.0f}) px，"
                     f"{clusters[0]['n']} 对特征点同向吻合。这是仿制图章 / 修复画笔的典型指纹："
                     f"用来抹掉一个人、一个水印，或者凭空多出一个物体。"))
    # 双压缩指标当前实现区分度不足（实测：未编辑原图 1.7~2.9，篡改图 1.75~1.78，
    # 且周期总落在搜索区间边界上），因此只展示不评分，避免制造误报。
    if mean_n < 0.6 and not camera:
        tp = max(0, tp - 10)
    tp = int(min(96, tp))

    # 判词口径（2026-11-30 改写）：这三档描述的是「加工痕迹有多少」，
    # 不是「是不是 AI 生成」。
    # 依据：同一批真实照片只做 LANCZOS 放大（内容一字未改），AI 判定率就从
    # 8.3% 跳到 91.7%（复现见 confound_test.py）。这说明这类统计特征测的是
    # 「有没有被上采样 / 重压缩 / 降噪抹平」，与图像来源无关。
    # 所以这里只报证据强度，不下定性结论。
    v_ai = ("疑点较多，但仍不能定性" if ai >= 60
            else ("有若干可疑加工痕迹" if ai >= 30 else "未发现明显加工痕迹"))
    AI_CAVEAT = ("本项统计的是加工痕迹（上采样、重压缩、降噪抹平），不是图像来源。"
                 "实测它无法区分「AI 生成」与「被平台处理过的真实照片」"
                 "（512 张真图放大后 91.7% 被误判），请当线索看，不要当结论。")
    v_tp = "高度疑似被篡改" if tp >= 55 else ("存在编辑痕迹" if tp >= 28 else "未发现明显篡改痕迹")

    # ---------------- 学习型检测器（这一路才是能拿出去说的）
    # 阈值与数字全部从 out/ai_fuse.json 读，不在这里写死：
    # 之前 0.474 是"全体真图合并 5% 误报"标出来的，但合并集合里 CocoGlide 占
    # 120/170，把微信(41)和手机(9)的权重压没了，等于变相加严。
    # 改成按最坏分组误报标定后，0.30 就能达到 78.0% 召回 / 7.3% 最坏误报。
    hf_p = hf_det["p_ai"] if hf_det else None
    hf_thr, hf_tier1, hf_tier2 = 0.10, 0.50, 0.20
    hf_rec, hf_fpr, hf_n = 0.867, 0.025, 320
    try:
        _calib = next((_p for _p in (RUNS / "ai_fuse.json", CALIB)
                       if os.path.isfile(_p)), None)
        with open(_calib, encoding="utf-8") as fh_:
            _c = json.load(fh_)
        hf_thr = float(_c["threshold"])
        hf_tier1 = float(_c.get("tiers", {}).get("very_likely", hf_tier1))
        hf_tier2 = float(_c.get("tiers", {}).get("likely", hf_tier2))
        hf_rec = float(_c.get("recall", hf_rec))
        hf_fpr = float(_c.get("worst_fpr", hf_fpr))
        hf_n = int(_c.get("validated_on", hf_n))
    except Exception:
        pass
    if hf_p is None:
        v_hf = "未启用（缺另一套 Python 环境或模型文件）"
    elif hf_p >= hf_tier1:
        v_hf = "很可能是 AI 生成"
    elif hf_p >= hf_tier2:
        v_hf = "疑似 AI 生成"
    elif hf_p >= hf_thr:
        v_hf = "有 AI 生成迹象，但证据偏弱"
    else:
        v_hf = "未发现 AI 生成特征"

    # ---------------- 可视化
    orig = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cmv = orig.copy()
    for c in clusters:
        for p1, p2 in zip(c["src"][:60], c["dst"][:60]):
            a = (int(p1[0]), int(p1[1]))
            d = (int(p2[0]), int(p2[1]))
            cv2.line(cmv, a, d, (0, 255, 255), 1, cv2.LINE_AA)
            cv2.circle(cmv, a, 3, (0, 0, 255), -1)
            cv2.circle(cmv, d, 3, (255, 80, 0), -1)
        for pts, col in ((c["src"], (0, 0, 255)), (c["dst"], (255, 80, 0))):
            x0, y0 = pts.min(0).astype(int)
            x1, y1 = pts.max(0).astype(int)
            cv2.rectangle(cmv, (x0 - 12, y0 - 12), (x1 + 12, y1 + 12), col, 2)

    blk_norm = np.clip((np.median(blk) - blk) / 0.6 + 0.25, 0, 1)
    zn_up = cv2.resize(zn, (W, H), interpolation=cv2.INTER_LINEAR)
    score_up = cv2.resize(score_map, (W, H), interpolation=cv2.INTER_LINEAR)

    tf_overlay = None
    tf_heat = None
    if tf:
        m = tf["map"]
        tf_heat = heat(np.clip(m, 0, 1))
        tf_overlay = orig.copy()
        # 概率图半透明叠在原图上，比纯热图更直观
        tf_overlay = cv2.addWeighted(tf_overlay, 0.55, tf_heat, 0.45, 0)
        for b in tf_boxes:
            x0, y0, x1, y1 = b["box"]
            cv2.rectangle(tf_overlay, (x0, y0), (x1, y1), (0, 0, 255), 2)
            cv2.putText(tf_overlay, f"{b['prob']:.2f}",
                        (x0 + 4, max(16, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                        .55, (0, 0, 255), 2, cv2.LINE_AA)

    metrics = [
        ("噪声残差 σ", f"{mean_n:.2f}", "实测手机原图中位约 1.1~1.5（现代机型降噪很强），"
                                        "低不代表是 AI，只代表没有明显颗粒"),
        ("高频/低频能量比", f"{spec['hf']:.4f}", "实拍约 0.10；<0.03 说明高频被平滑掉"),
        ("功率谱斜率", f"{spec['slope']:+.2f}", "实拍约 -1.8；更陡 = 更平滑"),
        ("8×8 网格比（中位）", f"{blk_med:.3f}", "正常 JPEG 约 1.3~1.5；接近 1.0 说明没有对齐的 8×8 网格（PNG 或图像被缩放/重采样过）"),
        ("复制-移动匹配组", f"{len(clusters)}", "每组 ≥10 对特征点、比值检验通过、NCC>0.92 才计入"),
        ("双压缩强度（仅参考）", f"{dqs:.2f} @ 周期 {dqp}", "本版本区分度不足，不参与评分：实测未编辑原图反而更高"),
    ]
    if tf:
        metrics.insert(0, ("TruFor 篡改分数", f"{tf['score']:.3f}",
                           ">0.5 倾向有篡改，>0.85 基本确定；注意它判的是「改没改过」，不是「是不是 AI 生成」"))
        metrics.insert(1, ("TruFor 高概率面积", f"{float((tf['map'] > 0.5).mean()):.2%}",
                           "概率图中 >0.5 的像素占比"))

    return {
        "name": os.path.basename(path), "path": path,
        "size": f"{im.width}×{im.height}", "format": im.format or "?",
        "ai": ai, "v_ai": v_ai, "ai_why": why, "ai_caveat": AI_CAVEAT,
        "hf": hf_det, "v_hf": v_hf, "hf_thr": hf_thr,
        "hf_tier1": hf_tier1, "hf_tier2": hf_tier2,
        "hf_rec": hf_rec, "hf_fpr": hf_fpr, "hf_n": hf_n,
        "tp": tp, "v_tp": v_tp, "twhy": twhy, "tech": tech,
        "meta": mrows, "findings": finds, "metrics": metrics,
        "tf": {"score": tf["score"], "nbox": len(tf_boxes),
               "sec": tf["seconds"]} if tf else None,
        # 原始数值（不格式化）。render() 用 metrics 里那些字符串就够，
        # 这个给 eval_batch.py 算统计用，省得去正则解析人类可读的文本。
        "raw": {"noise": float(mean_n), "hf": float(spec["hf"]),
                "slope": float(spec["slope"]), "blk": float(blk_med),
                "dqs": float(dqs), "dqp": int(dqp)},
        # 原始概率图（float32，体积大）。render() 不用它，只有 eval_batch.py
        # 算定位 IoU 时才需要，用完必须立刻 del，否则批量评测会把内存吃爆。
        "tfraw": tf["map"] if tf else None,
        "imgs": {
            "orig": b64(orig), "ela": b64(heat(emap / (np.percentile(emap, 99.5) + 1e-6))),
            "tf": b64(tf_overlay) if tf_overlay is not None else None,
            "tfmap": b64(tf_heat) if tf_heat is not None else None,
            "blk": b64(heat(blk_norm)), "noise": b64(heat(np.clip(np.abs(zn_up) / 4, 0, 1))),
            "score": b64(heat(np.clip(score_up, 0, 1))), "cm": b64(cmv),
            "spec": b64(cv2.applyColorMap(spec["vis"], cv2.COLORMAP_INFERNO)),
        },
    }


# ------------------------------------------------------------------ 报告

CSS = """
:root{--bg:#f5f6f8;--card:#fff;--ink:#17191d;--dim:#6b7280;--line:#e6e8eb;--blue:#1a73e8}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);line-height:1.75;
font-family:-apple-system,"Segoe UI","Microsoft YaHei",sans-serif}
.wrap{max-width:1060px;margin:0 auto;padding:36px 20px 90px}
h1{font-size:27px;margin:0 0 6px}
.lead{color:var(--dim);font-size:13px;margin-bottom:26px}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:22px 24px;
margin-bottom:18px;box-shadow:0 1px 2px rgba(16,24,40,.04)}
h2{font-size:17px;margin:0 0 16px;padding-left:11px;border-left:3px solid var(--blue);line-height:1.3}
h3{font-size:13.5px;margin:20px 0 8px;color:#374151;font-weight:600}
.score{display:flex;gap:14px;flex-wrap:wrap;margin-bottom:4px}
.sbox{flex:1;min-width:220px;border:1px solid var(--line);border-radius:12px;padding:15px 18px}
.slabel{font-size:12.5px;color:var(--dim);margin-bottom:2px}
.snum{font-size:36px;font-weight:700;line-height:1.15;letter-spacing:-1px}
.snum small{font-size:14px;font-weight:400;color:#b0b5bd;letter-spacing:0}
.bar{height:6px;border-radius:3px;background:#eef0f3;margin:8px 0 7px;overflow:hidden}
.bar>i{display:block;height:100%;border-radius:3px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(290px,1fr));gap:14px}
figure{margin:0}
figure img{width:100%;border-radius:8px;border:1px solid var(--line);display:block;background:#fff}
figcaption{font-size:11.5px;color:var(--dim);margin-top:6px;line-height:1.5}
table{width:100%;border-collapse:collapse;font-size:13px}
td{padding:7px 6px;border-bottom:1px solid #f2f3f5;vertical-align:top}
td:first-child{color:var(--dim);width:30%;white-space:nowrap}
td.hint{color:#9aa1ab;font-size:12px}
ul{margin:4px 0 0 16px;padding:0;font-size:13.5px}
li{margin:5px 0}
.hi{color:#c5221f;font-weight:600}.md{color:#b06000}.lo{color:var(--dim)}
.tech{display:flex;gap:14px;padding:12px 0;border-bottom:1px dashed var(--line);font-size:13.5px}
.tech:last-child{border-bottom:0}
.tech b{flex:0 0 150px;color:#b3261e}
.note{font-size:12.5px;color:#4b5563;background:#f8f9fb;border:1px solid #eef0f3;
border-radius:10px;padding:13px 15px}
.why li{color:#374151}
.pill{display:inline-block;font-size:11.5px;padding:2px 9px;border-radius:999px;
background:#eef2ff;color:#3949ab;margin-right:6px}
code{background:#f2f3f5;padding:1px 5px;border-radius:4px;font-size:12px}
"""


def render(rs, out):
    body = []
    for r in rs:
        ac = "#c5221f" if r["ai"] >= 60 else ("#b06000" if r["ai"] >= 30 else "#0f7b3f")
        tc = "#c5221f" if r["tp"] >= 55 else ("#b06000" if r["tp"] >= 28 else "#0f7b3f")

        # 学习型检测器那一格：没有就明说没有，不拿手工分冒充
        if r.get("hf") and r["hf"].get("p_ai") is not None:
            hp = r["hf"]["p_ai"]
            hc = ("#c5221f" if hp >= r["hf_tier1"]
                  else ("#b06000" if hp >= r["hf_tier2"] else "#0f7b3f"))
            hfbox = f"""
    <div class="sbox">
      <div class="slabel">AI 生成可能性（学习型模型）</div>
      <div class="snum" style="color:{hc}">{hp*100:.0f}<small> %</small></div>
      <div class="bar"><i style="width:{hp*100:.1f}%;background:{hc}"></i></div>
      <div style="font-size:13px">{r['v_hf']}</div>
      <div style="font-size:11.5px;color:var(--dim);margin-top:8px;line-height:1.6">
        SigLIP + Swin + SwinV2 三个预训练模型的几何均值。
        {r['hf_n']} 张独立样本实测：阈值 {r['hf_thr']:.2f} 时抓出 {r['hf_rec']:.1%} 的
        AI 图，真实照片最坏误报 {r['hf_fpr']:.1%}。单看 SigLIP 会把微信图误判 31.7%，
        所以要求三个模型同时认同——这是拿召回换精度，不是能力不足。</div>
    </div>"""
        else:
            hfbox = """
    <div class="sbox">
      <div class="slabel">AI 生成可能性（学习型模型）</div>
      <div class="snum" style="color:#9aa0a6">—</div>
      <div style="font-size:13px">本轮未启用</div>
      <div style="font-size:11.5px;color:var(--dim);margin-top:8px;line-height:1.6">
        需要另一套装了 transformers 的 Python 环境和本地模型文件。
        缺这一路时，下面那格"加工痕迹"不能单独当作 AI 生成的结论。</div>
    </div>"""
        finds = "".join(
            f'<li class="{"hi" if lv=="high" else ("md" if lv=="mid" else "lo")}">{t}</li>'
            for lv, t in r["findings"]) or '<li class="lo">无</li>'
        tech = "".join(f'<div class="tech"><b>{n}</b><span>{d}</span></div>'
                       for n, d in r["tech"]) or '<div class="tech lo">未识别出具体篡改手法</div>'
        mets = "".join(f"<tr><td>{k}</td><td><code>{v}</code><br><span class='hint'>{h}</span></td></tr>"
                       for k, v, h in r["metrics"])
        meta = "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in r["meta"])
        why = "".join(f"<li>{w}</li>" for w in r["ai_why"]) or '<li class="lo">无异常信号</li>'
        twhy = "".join(f"<li>{w}</li>" for w in r["twhy"]) or '<li class="lo">无</li>'

        if r["imgs"].get("tf"):
            tf_fig = (f'<figure><img src="{r["imgs"]["tf"]}"><figcaption>'
                      f'<b>TruFor 像素级定位</b>：红色概率叠加在原图上，红框为高概率区域'
                      f'（整图篡改概率 <code>{r["tf"]["score"]:.3f}</code>，'
                      f'{r["tf"]["nbox"]} 处区域，{r["tf"]["sec"]:.1f}s）</figcaption></figure>')
        else:
            tf_fig = ""

        body.append(f"""
<div class="card">
  <h2>{r['name']}</h2>
  <div class="lead" style="margin:-8px 0 16px">{r['size']} · {r['format']}</div>
  <div class="score">
    {hfbox}
    <div class="sbox">
      <div class="slabel">加工痕迹强度（统计特征）</div>
      <div class="snum" style="color:{ac}">{r['ai']}<small> /100</small></div>
      <div class="bar"><i style="width:{r['ai']}%;background:{ac}"></i></div>
      <div style="font-size:13px">{r['v_ai']}</div>
      <div style="font-size:11.5px;color:var(--dim);margin-top:8px;line-height:1.6">{r['ai_caveat']}</div>
    </div>
    <div class="sbox">
      <div class="slabel">篡改 / 合成倾向</div>
      <div class="snum" style="color:{tc}">{r['tp']}<small> /100</small></div>
      <div class="bar"><i style="width:{r['tp']}%;background:{tc}"></i></div>
      <div style="font-size:13px">{r['v_tp']}</div>
    </div>
  </div>
</div>

<div class="card">
  <h2>它认为这张图被怎么"P"过</h2>
  {tech}
  <h3>篡改分是怎么来的（每条都是一次加权）</h3>
  <ul class="why">{twhy}</ul>
  <h3>加工痕迹分是怎么来的（只说明"被动过"，不说明"是 AI"）</h3>
  <ul class="why">{why}</ul>
</div>

<div class="card">
  <h2>证据图</h2>
  <div class="grid">
    <figure><img src="{r['imgs']['orig']}"><figcaption><b>原图</b></figcaption></figure>
    {tf_fig}
    <figure><img src="{r['imgs']['cm']}"><figcaption><b>复制-移动匹配</b>：黄线连接"同一片像素"的两处坐标，红/蓝框是源区与目标区</figcaption></figure>
    <figure><img src="{r['imgs']['ela']}"><figcaption><b>ELA 重压缩残差</b>：亮 = 该处重压缩时变化大，与周边明显断层说明有另一套压缩历史</figcaption></figure>
    <figure><img src="{r['imgs']['blk']}"><figcaption><b>8×8 网格一致性</b>：越亮 = 该处压缩栅格与全图越不对齐（拼接贴图的指纹）</figcaption></figure>
    <figure><img src="{r['imgs']['noise']}"><figcaption><b>噪声残差 z 分数</b>：偏离越多越亮，纹理本身也会抬高它，需结合 ELA 一起看</figcaption></figure>
    <figure><img src="{r['imgs']['score']}"><figcaption><b>异常度融合图</b>：三路信号综合，<b>仅供人工复核</b>，不代表已确认篡改</figcaption></figure>
    <figure><img src="{r['imgs']['spec']}"><figcaption><b>对数功率谱</b>：横竖条纹是图像结构，整体衰减越快越像"被生成/被平滑"</figcaption></figure>
  </div>
</div>

<div class="card">
  <h2>量化指标</h2>
  <table>{mets}</table>
</div>

<div class="card">
  <h2>元数据与线索</h2>
  <ul>{finds}</ul>
  <h3>原始字段</h3>
  <table>{meta or '<tr><td colspan="2" class="lo">无可用元数据</td></tr>'}</table>
</div>""")

    head = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>图像取证报告</title>
<style>{CSS}</style></head><body><div class="wrap">
<h1>图像取证分析报告</h1>
<div class="lead">{len(rs)} 个样本 · aiforensic.py 生成 · 分数是概率性判断，不是法庭级结论</div>"""

    tail = """
<div class="card">
  <h2>原理与局限（务必读）</h2>
  <p style="font-size:13.5px;margin:0 0 10px">
  四层结构，各管一件事，<b>分数分开报，不合并成一个「可疑度」</b>：</p>
  <ul>
    <li><b>L0 学习型检测器</b>（SigLIP + Swin 融合）——<b>只有这一层在回答"是不是 AI 生成"</b>。
        实测工作点（320 张独立样本：AI 150 / 真图 170，两批抽样互相验证过）：
        阈值 0.10 时 AI 检出 86.7%，真实照片最坏误报 2.5%
        （CocoGlide 3/120、微信 1/41、手机 0/9），融合 AUC 0.9661。
        收紧到 0.20 是 80.0% / 1.7%，0.50 是 67.3% 且三组真实照片误报全为 0。</li>
    <li><b>L1 手工特征</b>（噪声 / 频谱 / 8×8 网格 / 双压缩 / EXIF）——可解释的旁证，
        每条都能追到具体数值。<b>它回答的是「这张图被加工过没有」，不是「是不是 AI」</b>，
        所以现在叫"加工痕迹强度"，不再叫 AI 分。</li>
    <li><b>L2 TruFor</b>（CVPR 2023）——像素级定位，负责回答「改在哪儿」。它看 RGB 语义 + Noiseprint++ 噪声指纹，
        判的是<b>这块像素有没有被动过</b>，<b>不是</b>「是不是 AI 生成」。所以一张纯 AI 出图在它眼里是干净的，这不是 bug。</li>
    <li><b>L3 复制-移动</b>（SIFT + 比值检验）——克隆类篡改的精确位移与源/目标区域。</li>
  </ul>
  <h3>为什么手工特征不能判 AI（2026-11-30 实测）</h3>
  <p style="font-size:13.5px;margin:0 0 6px">
  拿同一批真实照片（CocoGlide 真图组），<b>内容一个字不改</b>，只做一件事——
  用 LANCZOS 把 512 放大到 1024，再喂给按手工特征拟合的模型：</p>
  <ul>
    <li>原样：中位分 0.072，被判为 AI 的占 <b>8.3%</b></li>
    <li>放大到 1024：中位分 0.967，被判为 AI 的占 <b>91.7%</b></li>
  </ul>
  <p style="font-size:13.5px;margin:0 0 6px">
  而 AI 图缩到 512 之后仍然 100% 被判为 AI。结论：这类统计特征抓到的是
  <b>「这张图被上采样过」</b>，不是「AI 生成」——扩散模型解码器的 upsampler 和
  LANCZOS 插值留下的是同一类周期性高频痕迹，数学上不可区分。</p>
  <p style="font-size:13.5px;margin:0">
  佐证：各来源的特征中位数只分成两簇——
  <code>真图(noise 1.48, nyq 0.010) ≈ AI局部重绘(1.48, 0.014)</code>
  和 <code>微信真图(0.00, 0.060) ≈ AI生成图(0.00, 0.059)</code>。
  分界线是<b>「有没有被平台加工过」</b>，跟图像来源无关。所以手工特征已降级为旁证。</p>
  <h3>已知会出错的地方</h3>
  <ul>
    <li><b>TruFor 在平滑大面（天空、水面、纯色墙）会误报局部概率</b>：实测一张干净的海景照，
        概率图有 26% 面积 &gt;0.5，但整图 score 只有 0.315。所以出框加了两道门 ——
        整图 score 必须 ≥0.5，且区域平均概率 ≥0.75，否则只给热图不给框。</li>
    <li><b>TruFor 整图分数上限有限</b>：在 CocoGlide 512 组配对上的 AUC 只有 0.753。
        阈值 0.5 时误报 6.6%、召回 35.4%；放到 16.6% 误报才能召回 56.4%。
        真图里出现过 0.990 的高分，篡改图中位数才 0.334，两者分布大面积重叠。</li>
    <li><b>学习型模型会冤枉"被平台处理过的真实照片"</b>：41 张微信图里 7.3% 被判成 AI，
        9 张手机原图 0%。单独用 SigLIP 时微信误报高达 31.7%，所以必须两个模型同时认同
        （几何均值），代价是 AI 检出率从 94.7% 掉到 66.7%。这是精度与召回的交换，不是 bug。</li>
    <li><b>AI 图如果被转发压缩过，仍会漏检</b>。压缩会削掉模型依赖的高频细节，
        这是物理极限，不是参数没调好。</li>
    <li><b>复制-移动只假设平移</b>：克隆时若做了旋转、缩放、局部变形，比值检验会失效而漏检。</li>
    <li><b>元数据</b>是唯一能出铁证的一层，但社交平台普遍剥 EXIF，缺失不代表造假。</li>
    <li><b>语义是否合理，本工具完全不看</b>：它只判像素有没有被动过，不管动过之后画面讲不讲得通。</li>
  </ul>
  <div class="note" style="margin-top:14px">
  <b>这是一份「取证助手」，不是「测谎仪」。</b>它能告诉你：这张图有没有被 Photoshop 碰过、有没有把一块像素
  搬来过、哪块区域的压缩历史与周围不同、高频是不是被抹平了。它不能告诉你：画面里的那个人是不是真的存在过。<br><br>
  <b>还能往上走的地方</b>：AI 生成判定这一层目前是手工统计特征，最该补的是学习型检测器（AIDE / UnivFD / NPR）。
  但它们的权重基本都在 HuggingFace 上，而本机访问 HF 是超时的，要接得先解决镜像源。
  另外 TruFor 是<b>非商业研究许可</b>，产品化需要换方案。<br><br>
  还必须清楚：这是军备竞赛。扩散模型每升级一代（尤其加入真实噪声模型和相机模拟后），
  所有基于统计特征的检测器准确率都会明显下滑。没有任何单一工具能给出「绝对真伪」。
  </div>
</div>
</div></body></html>"""
    html = head + "".join(body) + tail
    os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(html)


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 1
    out, files, i, use_tf, use_hf = str(RUNS / "forensic_report.html"), [], 1, True, True
    while i < len(argv):
        if argv[i] in ("-o", "--out"):
            out = argv[i + 1]
            i += 2
            continue
        if argv[i] in ("--no-tf", "--no-trufor"):
            use_tf = False
            i += 1
            continue
        if argv[i] in ("--no-hf", "--no-ai"):
            use_hf = False
            i += 1
            continue
        files.append(argv[i])
        i += 1

    rs = []
    for p in files:
        if not os.path.exists(p):
            print(f"[跳过] {p}")
            continue
        print(f"[分析] {p:<34}", end="", flush=True)
        try:
            r = analyze(p, use_trufor=use_tf, use_hf=use_hf)
        except Exception as e:
            print(f" 失败: {e}")
            continue
        rs.append(r)
        tfs = f"TruFor={r['tf']['score']:.3f}" if r["tf"] else "TruFor=关"
        hfs = (f"  学习型={r['hf']['p_ai']*100:.0f}%" if r.get("hf")
               and r["hf"].get("p_ai") is not None else "  学习型=关")
        print(f" 痕迹={r['ai']:3d}  篡改={r['tp']:3d}  {tfs}{hfs}   "
              f"{r['v_hf']} / {r['v_tp']}")

    if not rs:
        print("没有成功分析的图片")
        return 1
    render(rs, out)
    print(f"\n报告: {os.path.abspath(out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
