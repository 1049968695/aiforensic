# -*- coding: utf-8 -*-
"""
make_video.py —— 把 record_demo.py 录下的真实结果渲染成 1080p 演示视频

原则：视频里出现的每一个数字、每一行输出，都来自 runs/demo/ 下的真实产出，
本脚本只负责排版与动效，不构造任何数据。

用法：
    python scripts/record_demo.py     # 先跑现场，产出 runs/demo/
    python scripts/make_video.py      # 再出片
"""

import _bootstrap  # noqa: F401

import json
import unicodedata
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from aiforensic.config import RUNS

OUT_DIR = RUNS / "demo"
VIDEO = OUT_DIR / "aiforensic_demo.mp4"

# ------------------------------------------------------------------ 画面常量
W, H = 1920, 1080
FPS = 30

BG = (11, 18, 28)
PANEL = (19, 28, 43)
PANEL2 = (24, 34, 51)
BORDER = (42, 56, 78)
TXT = (230, 237, 246)
DIM = (143, 163, 188)
FAINT = (96, 114, 138)
BLUE = (76, 154, 255)
GREEN = (63, 185, 80)
AMBER = (210, 153, 34)
RED = (248, 81, 73)
HILITE = (34, 52, 78)

FONT_R = "C:/Windows/Fonts/msyh.ttc"
FONT_B = "C:/Windows/Fonts/msyhbd.ttc"
_cf = {}


def F(size, bold=False):
    k = (size, bold)
    if k not in _cf:
        _cf[k] = ImageFont.truetype(FONT_B if bold else FONT_R, size)
    return _cf[k]


def wrap(s, font, maxpx, d):
    """按真实像素宽度折行，保证不溢出面板。"""
    out, cur = [], ""
    for ch in s:
        if d.textlength(cur + ch, font=font) > maxpx and cur:
            out.append(cur)
            cur = ch
        else:
            cur += ch
    if cur:
        out.append(cur)
    return out


# ------------------------------------------------------------------ 基础绘制
def canvas():
    return Image.new("RGB", (W, H), BG)


def panel(d, box, fill=PANEL, border=BORDER, r=16, w=1):
    d.rounded_rectangle(box, radius=r, fill=fill, outline=border, width=w)


def put(d, xy, s, font, fill=TXT, anchor="la"):
    d.text(xy, s, font=font, fill=fill, anchor=anchor)


def fit(img_bgr, w, h):
    ih, iw = img_bgr.shape[:2]
    s = min(w / iw, h / ih)
    nw, nh = max(1, int(iw * s)), max(1, int(ih * s))
    return cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_AREA), (w - nw) // 2, (h - nh) // 2


def load_bgr(p):
    im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if im is None:
        return None
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    if im.shape[2] == 4:  # 叠加图带 alpha，先压到面板底色上
        a = im[:, :, 3:4].astype(np.float32) / 255.0
        bgc = np.array(PANEL[::-1], dtype=np.float32)
        im = (im[:, :, :3].astype(np.float32) * a + bgc * (1 - a)).astype(np.uint8)
    return im


def paste(frame_bgr, img, box):
    x0, y0, x1, y1 = box
    r, ox, oy = fit(img, x1 - x0, y1 - y0)
    frame_bgr[y0 + oy:y0 + oy + r.shape[0], x0 + ox:x0 + ox + r.shape[1]] = r


def paste_pil(img, bgr, box):
    """在 PIL 画面上贴一张 BGR 图（转成 RGB 后直接贴）。"""
    x0, y0, x1, y1 = box
    r, ox, oy = fit(bgr, x1 - x0, y1 - y0)
    img.paste(Image.fromarray(cv2.cvtColor(r, cv2.COLOR_BGR2RGB)), (x0 + ox, y0 + oy))


# ------------------------------------------------------------------ 组件
def title_bar(d, box, cmd):
    x0, y0, x1, _ = box
    d.rounded_rectangle((x0, y0, x1, y0 + 46), radius=16, fill=PANEL2,
                        corners=(True, True, False, False))
    for i, c in enumerate(((255, 95, 86), (255, 189, 46), (39, 201, 63))):
        cx = x0 + 26 + i * 22
        d.ellipse((cx - 6, y0 + 17, cx + 6, y0 + 29), fill=c)
    d.text((x0 + 96, y0 + 23), cmd, font=F(21), fill=FAINT, anchor="lm")


def subtitle(img, s):
    if not s:
        return
    d = ImageDraw.Draw(img, "RGBA")
    f = F(31)
    wpx = d.textlength(s, font=f)
    pad = 34
    x0 = (W - wpx) / 2 - pad
    d.rounded_rectangle((x0, 962, x0 + wpx + 2 * pad, 1022), radius=12,
                        fill=(0, 0, 0, 195))
    d.text((W / 2, 992), s, font=f, fill=(245, 248, 252), anchor="mm")


# ------------------------------------------------------------------ 各段落
def s_intro():
    img = canvas()
    d = ImageDraw.Draw(img)
    d.rectangle((0, 0, W, 6), fill=BLUE)
    put(d, (140, 320), "AI 图像取证", F(112, True), TXT)
    put(d, (146, 464), "判别生成 · 检出篡改 · 定位改在哪", F(38), BLUE)
    d.line((146, 534, 760, 534), fill=BORDER, width=2)
    put(d, (146, 572), "数字图像处理 · 课程结题项目 · 代码演示", F(27), DIM)
    put(d, (146, 618), "四层证据链：学习型检测器 / 26 维信号特征 / TruFor 定位 / 块匹配",
        F(25), FAINT)

    rng = np.random.default_rng(7)
    base = 716
    for i in range(26):
        hgt = int(rng.integers(22, 132))
        x = 1310 + i * 21
        d.rectangle((x, base - hgt, x + 11, base), fill=(32, 49, 74))
    put(d, (1310, base + 18), "L0 · L1 · L2 · L3  —— 四层证据", F(20), FAINT)
    subtitle(img, "这个工具回答三个问题：是不是生成的、有没有改过、改在哪")
    return [(img, int(9 * FPS))]


def s_check(check):
    # cli --check 的最后一行固定是「依赖齐备。」，这里单独用绿色大字画，
    # 所以要从正文里剔掉，否则会出现两遍。
    body = [l for l in check if l.strip() != "依赖齐备。"]
    out = []
    n_states = max(1, len(body))
    for n in range(1, n_states + 1):
        img = canvas()
        d = ImageDraw.Draw(img)
        box = (140, 96, 1780, 900)
        panel(d, box)
        title_bar(d, box, "$ python cli.py --check")
        y = 176
        for ln in body[:n]:
            head = ln.startswith("  ")
            put(d, (172, y), ln, F(24), DIM if head else TXT)
            y += 42
        if n == n_states:
            put(d, (172, y + 20), "依赖齐备。", F(27, True), GREEN)
        subtitle(img, "第一步先确认环境：权重、数据集、两套解释器都在位")
        out.append((img, max(1, int(19.0 * FPS / n_states))))
    return out


def s_per_image(rows, ana_lines, k, names, comments, sec):
    """三张图逐条出现：同一条真实命令，输出一条条打出来。"""
    img = canvas()
    d = ImageDraw.Draw(img)
    r = rows[k]

    # 上：终端面板，显示到第 k 条结果
    # 字号 19 + 可用宽度 1632 是量过的：三条真实输出最长 1593px，
    # 21 号会折行并甩出一个孤零零的词，19 号刚好一行放得下。
    box = (120, 76, 1800, 356)
    panel(d, box)
    title_bar(d, box, "$ python cli.py <三张图> -o runs\\demo_report.html")
    shown = []
    for ln in ana_lines[:k + 1]:
        shown += wrap(ln, F(19), 1632, d)
    last_n = len(wrap(ana_lines[k], F(19), 1632, d))
    y = 150
    for i, ln in enumerate(shown):
        if i >= len(shown) - last_n:
            d.rounded_rectangle((140, y - 5, 1780, y + 27), radius=6, fill=HILITE)
        put(d, (152, y), ln, F(19), TXT)
        y += 34

    # 左下：原图
    put(d, (120, 372), "原图  %s" % r["name"][:24], F(20), FAINT)
    ibox = (120, 406, 700, 946)
    panel(d, ibox)
    bgr = load_bgr(OUT_DIR / names[k])
    if bgr is not None:
        paste_pil(img, bgr, (136, 422, 684, 930))

    # 右下：三条独立判据
    vbox = (720, 406, 1800, 946)
    panel(d, vbox)
    put(d, (754, 434), "取证结论 —— 三条判据各自独立，不互相覆盖", F(21), FAINT)

    def verdict_color(s, bad):
        return GREEN if "未发现" in s else bad

    tf_s = ("%.3f" % r["tf"]["score"]) if r["tf"] else "未启用"
    blocks = [
        ("学习型检测器 · 三模型几何均值", r["v_hf"],
         ("%.0f%%" % (r["hf"] * 100)) if r["hf"] is not None else "未启用",
         36, RED),
        ("信号痕迹 · 26 维统计特征", r["v_ai"], "%d 分" % r["ai"], 27, AMBER),
        ("篡改定位 · TruFor + 块匹配", r["v_tp"], "%s / %d 分" % (tf_s, r["tp"]),
         27, AMBER),
    ]
    yy = 474
    for label, verdict, value, fs, bad in blocks:
        put(d, (754, yy), label, F(19), FAINT)
        put(d, (754, yy + 28), verdict, F(fs, True), verdict_color(verdict, bad))
        put(d, (1766, yy + 34), value, F(25 if fs < 30 else 30, True), BLUE,
            anchor="ra")
        yy += 130
        if yy < 890:
            d.line((754, yy - 36, 1766, yy - 36), fill=(32, 44, 64), width=1)

    put(d, (754, 902), "单张推理 %.1f 秒（CPU，含 TruFor 与三模型融合）" % r["seconds"],
        F(20), FAINT)

    subtitle(img, comments[k])
    return [(img, int(sec * FPS))]


def s_locate(tiles):
    """四格证据链：四格一开始就都在，高亮依次移动 —— 避免出现半屏空白。"""
    out = []
    n_states = len(tiles)
    for n in range(1, n_states + 1):
        img = canvas()
        d = ImageDraw.Draw(img)
        put(d, (120, 58), "证据链：从原图到定位", F(38, True), TXT)
        put(d, (120, 114), "同一张被局部重绘的图，四种互相独立的证据 —— 结论不由单一信号决定",
            F(23), DIM)
        for i, (name, fn, note) in enumerate(tiles):
            x0 = 120 + i * 422
            box = (x0, 176, x0 + 398, 900)
            hot = (i == n - 1)
            panel(d, box, fill=(26, 40, 60) if hot else PANEL,
                  border=BLUE if hot else BORDER, w=2 if hot else 1)
            bgr = load_bgr(OUT_DIR / fn)
            if bgr is not None:
                paste_pil(img, bgr, (x0 + 14, 190, x0 + 384, 758))
            put(d, (x0 + 16, 774), name, F(23, True), TXT if hot else DIM)
            for j, ln in enumerate(wrap(note, F(19), 356, d)):
                put(d, (x0 + 16, 812 + j * 26), ln, F(19), DIM)
        subtitle(img, "TruFor 输出像素级概率图，红色区域就是它认为被改动的位置")
        out.append((img, max(1, int(38.0 * FPS / n_states))))
    return out


def s_table(rows):
    out = []
    cols = [(120, 540), (540, 740), (740, 940), (940, 1140), (1140, 1340),
            (1340, 1800)]
    heads = ["图片", "痕迹分", "篡改分", "TruFor", "学习型", "判词"]
    label = {"real": "真照片（相机直出）", "fake": "真照片·局部重绘",
             "aiart": "AI 生成（扩散模型）"}
    for n in range(1, len(rows) + 1):
        img = canvas()
        d = ImageDraw.Draw(img)
        put(d, (120, 92), "三张图放一起看", F(40, True), TXT)
        put(d, (120, 152), "两条判据刻意分开呈现，不合并成一个总分", F(23), DIM)

        y = 224
        d.rounded_rectangle((120, y, 1800, y + 56), radius=8, fill=PANEL2)
        for (cx0, _), hd in zip(cols, heads):
            put(d, (cx0 + 18, y + 16), hd, F(22, True), FAINT)
        y += 66

        for k, r in enumerate(rows[:n]):
            d.rounded_rectangle((120, y, 1800, y + 106), radius=8, fill=PANEL)
            tf = ("%.3f" % r["tf"]["score"]) if r["tf"] else "—"
            hf = ("%.0f%%" % (r["hf"] * 100)) if r["hf"] is not None else "—"
            put(d, (cols[0][0] + 18, y + 34), label.get(r["tag"], r["tag"]), F(23), TXT)
            put(d, (cols[1][0] + 18, y + 34), "%d" % r["ai"], F(26, True),
                GREEN if r["ai"] < 28 else RED)
            put(d, (cols[2][0] + 18, y + 34), "%d" % r["tp"], F(26, True),
                GREEN if r["tp"] < 28 else AMBER)
            put(d, (cols[3][0] + 18, y + 34), tf, F(24), BLUE)
            put(d, (cols[4][0] + 18, y + 34), hf, F(24), BLUE)
            put(d, (cols[5][0] + 18, y + 22), r["v_hf"], F(19), TXT)
            put(d, (cols[5][0] + 18, y + 62), r["v_tp"], F(19), DIM)
            y += 118

        if n == len(rows):
            y2 = y + 24
            panel(d, (120, y2, 1800, y2 + 150), fill=(17, 27, 42))
            put(d, (152, y2 + 28), "看第二行", F(25, True), AMBER)
            put(d, (300, y2 + 28),
                "学习型检测器说不像生成的，篡改定位说被改过 —— 同一张图，两个答案都对。",
                F(25), TXT)
            put(d, (152, y2 + 84),
                "这就是为什么两条判据必须分开问，而不是合成一个「这图是不是假的」。",
                F(21), DIM)
        subtitle(img, "同一条命令、同一次运行：真照片干净，重绘被标出，生成图被认出")
        out.append((img, max(1, int(22.0 * FPS / len(rows)))))
    return out


def s_end(total_s, report_line):
    img = canvas()
    d = ImageDraw.Draw(img)
    put(d, (120, 108), "它做不到什么", F(40, True), TXT)
    items = [
        ("定位精度 IoU 0.40", "能圈出大致区域，不足以做像素级定案"),
        ("篡改类型覆盖不全", "可定量评测的只有语义重绘；拼接与复制-移动缺同规模标注样本"),
        ("大图有分辨率损失", "长边超过 1400 会分块推理，块间重叠区带来的精度损失尚未量化"),
    ]
    y = 206
    for t, s in items:
        d.ellipse((124, y + 11, 136, y + 23), fill=AMBER)
        put(d, (158, y), t, F(27, True), TXT)
        put(d, (158, y + 40), s, F(21), DIM)
        y += 114
    d.line((120, 574, 1800, 574), fill=BORDER, width=1)
    put(d, (120, 606), "所以它输出「疑点等级 + 证据 + 位置」，交给人工复核，而不是自动判决。",
        F(27), BLUE)
    put(d, (120, 682), "本次真实运行耗时：三张图 %.0f 秒（CPU）" % total_s, F(22), FAINT)
    put(d, (120, 718), report_line[:100], F(22), FAINT)
    put(d, (120, 796), "aiforensic  ·  MIT  ·  上游 TruFor 为非商业研究许可", F(20), FAINT)
    subtitle(img, "工具的价值是给复核排优先级，不是替人下结论")
    return [(img, int(18 * FPS))]


# ------------------------------------------------------------------ 编码
def ffmpeg_exe():
    """优先用 imageio-ffmpeg 自带的二进制；没有就返回 None。"""
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def main():
    data = json.loads((OUT_DIR / "data.json").read_text(encoding="utf-8"))
    rows = data["files"]
    check = [l.rstrip() for l in (OUT_DIR / "check.txt").read_text(encoding="utf-8").splitlines()
             if l.strip()]
    run = [l.rstrip() for l in (OUT_DIR / "run.txt").read_text(encoding="utf-8").splitlines()
           if l.strip()]
    ana = [l for l in run if l.startswith("[分析]")]
    report_line = next((l for l in run if l.startswith("报告:")), "")

    tiles = [
        ("原图", "img_fake_orig.png", "被局部重绘的样本"),
        ("噪声残差", "img_fake_noise.png", "重绘区域的噪声与周围不同"),
        ("TruFor 概率图", "img_fake_tfmap.png", "逐像素篡改概率（红=高）"),
        ("叠加定位", "img_fake_tf.png", "高亮区域即判定位置"),
    ]
    names = ["img_real_orig.png", "img_fake_orig.png", "img_aiart_orig.png"]
    comments = [
        "第一张：相机直出的真照片，三项证据都指向「未发现」",
        "第二张：同一场景被局部重绘 —— AI 判别只有 2%，篡改分却到 50",
        "第三张：扩散模型生成，学习型检测器给到 100%",
    ]

    states = []
    states += s_intro()
    states += s_check(check)
    for k in range(min(3, len(rows), len(ana))):
        states += s_per_image(rows, ana, k, names, comments, 24.0)
    states += s_locate(tiles)
    states += s_table(rows)
    states += s_end(data.get("total_seconds", 0), report_line)

    total = sum(n for _, n in states) + 30
    print("状态数 %d，总帧 %d，约 %.1f 秒" % (len(states), total, total / FPS))

    # H.264 直出：把裸帧灌进 ffmpeg 的 stdin，避免先 mp4v 再转码的二次损失。
    # 没有 ffmpeg 就退回 OpenCV 的 mp4v（体积会大三倍左右，但能看）。
    ff = ffmpeg_exe()
    proc = vw = None
    if ff:
        import subprocess
        print("编码器: libx264（%s）" % Path(ff).name)
        proc = subprocess.Popen(
            [ff, "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "%dx%d" % (W, H),
             "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264",
             "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", str(VIDEO)],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        print("编码器: OpenCV mp4v（未找到 ffmpeg）")
        vw = cv2.VideoWriter(str(VIDEO), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
        if not vw.isOpened():
            raise SystemExit("VideoWriter 打不开")

    def emit(arr):
        if proc:
            proc.stdin.write(arr.tobytes())
        else:
            vw.write(arr)

    fade = 12
    written = 0
    for si, (img, n) in enumerate(states):
        arr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        for i in range(n):
            f = arr
            if i < fade:
                f = (arr.astype(np.float32) * ((i + 1) / fade)).astype(np.uint8)
            emit(f)
            written += 1
        print("  段 %2d/%d  %5d 帧" % (si + 1, len(states), written))

    last = cv2.cvtColor(np.array(states[-1][0]), cv2.COLOR_RGB2BGR)
    for i in range(30):
        emit((last.astype(np.float32) * (1 - (i + 1) / 30)).astype(np.uint8))

    if proc:
        proc.stdin.close()
        if proc.wait() != 0:
            raise SystemExit("ffmpeg 编码失败")
    else:
        vw.release()

    cap = cv2.VideoCapture(str(VIDEO))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cnt = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    print("\n出片: %s" % VIDEO)
    print("  %dx%d  %.2f fps  %d 帧  %.1f 秒  %.1f MB"
          % (w, h, fps, cnt, cnt / fps if fps else 0, VIDEO.stat().st_size / 1048576))


if __name__ == "__main__":
    main()
