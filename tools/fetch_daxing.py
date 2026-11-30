# -*- coding: utf-8 -*-
"""Daxing 数据集：子集抽取 + 解包 + EXIF 质检。

Daxing（IEEE Access 2019）是 43400 张手机直出原图，90 台手机 / 22 个型号 /
5 个品牌，作者声明「全部直接从手机拷贝，没有任何后处理」。

官方下载在百度网盘（仓库 xyhcn/Daxing 的 README 里给出）：
    https://pan.baidu.com/s/1bXfgR1bX7qQvD5LcXyTjfA?pwd=2024
提取码 2024。分享链接必须登录百度账号、大文件必须用客户端，所以脚本
不碰下载环节 —— 你手动存下来，脚本负责后面全部脏活。

--------------------------------------------------------------------
为什么需要这个脚本，而不是直接 cp
--------------------------------------------------------------------
43400 张、几十 GB，全塞进评测目录既跑不动也没必要。而且这个项目要的
不是「随便一些 jpg」，是「确定没被处理过、EXIF 完整、分辨率够」的照片：

  * 带完整 EXIF 的才算「真实照片」正样本 —— 检测器里「有相机 EXIF 就
    降 AI 嫌疑」那条规则要靠它，缺了就等于少一路信号；
  * 被编辑器存过一次的图（Software 字段里写着 GIMP / Photoshop / 美图）
    已经不是纯样本，混进来会污染误报率统计；
  * 分辨率太低（<1600 长边）时噪声残差和频谱指标都会失真，这正是上一轮
    CocoGlide（256x256）暴露出来的问题。

所以脚本做四件事：解包 -> 逐个读 EXIF -> 按规则淘汰 -> 按机型分层抽样。

--------------------------------------------------------------------
用法
--------------------------------------------------------------------
  # 先看一眼包里有什么（不解压、不复制，几十秒出结果）
  python vendor/daxing_fetch.py --src "D:/下载/Daxing" --list

  # 正式抽样：3 个机型 x 每个 30 张
  python vendor/daxing_fetch.py --src "D:/下载/Daxing.zip" --models 3 --per-model 30

  # 直接吃自己手机导出的照片目录（Daxing 下不动时的替代方案）
  python vendor/daxing_fetch.py --src "D:/手机照片" --dest samples/eval/real_mine

输出：
  <dest>/*.jpg           挑出来的图，文件名 dx_<机型>_<原文件名>
  <dest>/_manifest.csv   每张图的 EXIF 快照（后面做微信压缩对照实验要用）
  <dest>/_rejected.csv   被淘汰的图和原因（可以直接看质检规则是否过严）
"""

import argparse
import csv
import hashlib
import io
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile

IMG_EXT = (".jpg", ".jpeg", ".jpe")
HEIC_EXT = (".heic", ".heif", ".dng", ".png", ".tif", ".tiff", ".bmp")

# 手机直出时 Software 字段常见的写法。只要包含这些厂商关键字就认为没被
# 第三方编辑器动过（安卓经常写 "HUAWEI VOG-AL00" 这种系统版本串）。
VENDOR_HINTS = (
    "huawei", "honor", "apple", "ios", "oppo", "vivo", "xiaomi", "redmi",
    "miui", "samsung", "android", "google", "oneplus", "realme", "meizu",
    "sony", "nokia", "motorola", "lenovo", "zte", "nubia", "iqoo", "pixel",
)
# 明确是编辑器的关键字，命中直接淘汰
EDITOR_HINTS = (
    "gimp", "photoshop", "lightroom", "snapseed", "picsart", "meitu", "美图",
    "affinity", "capture one", "darktable", "paint", "canva", "facetune",
    "vsco", "adobe", "luminar", "pixlr", "instagram", "wechat", "微信",
)

EXIF_MAKE = 271
EXIF_MODEL = 272
EXIF_SOFTWARE = 305
EXIF_DATETIME = 306
EXIF_ORIENT = 274


# ------------------------------------------------------------------ 源解析

def detect_source(src):
    """返回 (kind, path)，kind 是 dir / zip / 7z / rar。"""
    if not os.path.exists(src):
        return None, None
    if os.path.isdir(src):
        return "dir", src
    ext = os.path.splitext(src)[1].lower()
    if ext == ".zip":
        return "zip", src
    if ext in (".7z",):
        return "7z", src
    if ext in (".rar",):
        return "rar", src
    return None, None


def zip_name(info):
    """修正 zip 里 GBK 文件名乱码（Windows 打包时常发生）。"""
    name = info.filename
    if info.flag_bits & 0x800:      # 已经是 UTF-8
        return name
    try:
        return name.encode("cp437").decode("gbk")
    except Exception:
        return name


def iter_dir(src):
    for root, _, files in os.walk(src):
        for fn in files:
            p = os.path.join(root, fn)
            try:
                sz = os.path.getsize(p)
            except OSError:
                sz = 0
            rel = os.path.relpath(p, src)
            yield rel, sz, (lambda _p=p: open(_p, "rb").read())


def iter_zip(src):
    z = zipfile.ZipFile(src)
    for info in z.infolist():
        if info.is_dir():
            continue
        name = zip_name(info)
        yield name, info.file_size, (lambda _n=info: z.read(_n))


def find_extractor():
    """找 7z / UnRAR。返回 (可执行文件, 是否为7z)。"""
    for c in ("7z", "7za", "7zr"):
        p = shutil.which(c)
        if p:
            return p, True
    for p in (r"C:\Program Files\7-Zip\7z.exe",
              r"C:\Program Files (x86)\7-Zip\7z.exe"):
        if os.path.isfile(p):
            return p, True
    p = shutil.which("unrar") or shutil.which("UnRAR")
    if p:
        return p, False
    for p in (r"C:\Program Files\WinRAR\UnRAR.exe",
              r"C:\Program Files\WinRAR\Rar.exe"):
        if os.path.isfile(p):
            return p, False
    return None, False


def extract_archive(src, kind, workdir):
    """rar / 7z 先整包解到临时目录。返回解压后的目录，失败返回 None。"""
    exe, is_7z = find_extractor()
    if not exe and kind == "7z":
        try:
            import py7zr
            os.makedirs(workdir, exist_ok=True)
            with py7zr.SevenZipFile(src, mode="r") as z:
                z.extractall(workdir)
            return workdir
        except ImportError:
            pass

    if not exe:
        print("[!] 没有可用的解压工具，%s 解不开。" % kind)
        print("    三个办法，任选一个：")
        print("      1) 装 7-Zip（https://www.7-zip.org/），装完重跑本脚本")
        print("      2) 用资源管理器右键「全部解压缩」，再把 --src 指向解出来的目录")
        print("      3) pip install py7zr   （只对 .7z 有效）")
        return None

    os.makedirs(workdir, exist_ok=True)
    print("[*] 正在用 %s 解包到 %s" % (os.path.basename(exe), workdir))
    print("    注意：整包解开会占满磁盘（几十 GB 起步）。")
    if is_7z:
        cmd = [exe, "x", "-y", "-o" + workdir, src]
    else:
        cmd = [exe, "x", "-y", src, workdir + os.sep]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)
    except Exception as e:
        print("[!] 解包失败: %s" % e)
        return None
    if r.returncode not in (0, 1):        # unrar 返回 1 是警告，不算错
        print("[!] 解包失败，退出码 %d" % r.returncode)
        print((r.stdout or "")[-800:])
        return None
    return workdir


# ------------------------------------------------------------------ EXIF

def read_exif(data):
    """只解 JPEG 头部，不解像素。返回 dict；不是图片或打不开时返回 None。"""
    try:
        from PIL import Image
    except ImportError:
        print("[!] 缺 Pillow：pip install pillow")
        sys.exit(1)

    try:
        im = Image.open(io.BytesIO(data))
    except Exception:
        return None

    w, h = im.size
    fmt = (im.format or "").upper()
    d = {"w": w, "h": h, "format": fmt, "make": "", "model": "",
         "software": "", "datetime": ""}

    if fmt == "JPEG":
        try:
            ex = im.getexif()
            if ex:
                d["make"] = str(ex.get(EXIF_MAKE, "") or "").strip()
                d["model"] = str(ex.get(EXIF_MODEL, "") or "").strip()
                d["software"] = str(ex.get(EXIF_SOFTWARE, "") or "").strip()
                d["datetime"] = str(ex.get(EXIF_DATETIME, "") or "").strip()
                # 竖拍时 EXIF 的宽高是反的，用 Orientation 纠正一下
                if ex.get(EXIF_ORIENT, 1) in (6, 8):
                    d["w"], d["h"] = h, w
        except Exception:
            pass
    im.close()
    return d


def qc(meta, size, args):
    """返回 (是否合格, 淘汰原因)。"""
    if meta is None:
        return False, "打不开/不是图片"
    if meta["format"] != "JPEG":
        return False, "非 JPEG（%s）" % (meta["format"] or "?")
    long_side = max(meta["w"], meta["h"])
    if long_side < args.min_side:
        return False, "分辨率太低（%dx%d）" % (meta["w"], meta["h"])
    if not meta["make"] and not meta["model"]:
        return False, "没有相机 EXIF"

    sw = meta["software"].lower()
    if sw:
        # 黑名单优先：命中编辑器名字，一律淘汰，无商量
        for bad in EDITOR_HINTS:
            if bad in sw:
                return False, "被编辑过（Software=%s）" % meta["software"]
        # 白名单是可选项，默认关。原因：iPhone 的 Software 经常就是一个
        # 光秃秃的 iOS 版本号（14.4.2），不含任何厂商名，用白名单会误杀
        # 一大批真实原图。只有开了 --strict-software 才做这个额外检查。
        if args.strict_software:
            is_version = re.match(r"^[0-9][0-9.\s]*$", sw)
            if not is_version and not any(v in sw for v in VENDOR_HINTS):
                return False, "Software 字段可疑（%s）" % meta["software"]
    return True, ""


# ------------------------------------------------------------------ 分组

def slug(s, n=18):
    """机型名压成文件名前缀。只留 ASCII，避免路径里混进各种符号。"""
    s = re.sub(r"[^0-9A-Za-z]+", "-", s or "").strip("-")
    return (s or "unknown")[:n]


def group_of(rel, meta, mode="model"):
    """机型分组。

    model  按 EXIF 的 Make+Model（默认，Daxing 是 22 个型号）
    dir    按所在目录名（Daxing 的目录编码里含个体编号，能保证多样性）
    file   按文件名前缀（平铺结构时的兜底）
    """
    rel = rel.replace("\\", "/")
    parts = rel.split("/")

    if mode == "dir" and len(parts) >= 2:
        return parts[-2]
    if mode == "model" and meta and (meta["make"] or meta["model"]):
        return ("%s %s" % (meta["make"], meta["model"])).strip()
    if len(parts) >= 2:
        return parts[-2]
    stem = os.path.splitext(parts[-1])[0]
    return re.sub(r"[0-9]+", "", stem) or "unknown"


def safe_name(group, rel):
    """拼输出文件名。中文保留（Windows 没问题），只清掉路径非法字符。"""
    s = "dx_%s_%s" % (slug(group), os.path.basename(rel))
    s = s.replace(" ", "_")
    s = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "-", s)
    s = re.sub(r"[-_]{2,}", "-", s)
    return s


def list_only(members, limit=40):
    """只按路径统计，不解压。"""
    buckets = {}
    total, tsize = 0, 0
    t0 = time.time()
    for rel, sz, _ in members:
        if not rel.lower().endswith(IMG_EXT + HEIC_EXT):
            continue
        total += 1
        tsize += sz
        parts = rel.replace("\\", "/").split("/")
        g = parts[-2] if len(parts) >= 2 else "（平铺）"
        b = buckets.setdefault(g, [0, 0])
        b[0] += 1
        b[1] += sz
    def human(b):
        return "%.1f GB" % (b / 1073741824) if b >= 1073741824 else "%.0f MB" % (b / 1048576)

    print("共 %d 张图，%s，按目录分组：" % (total, human(tsize)))
    for g, (n, s) in sorted(buckets.items(), key=lambda kv: -kv[1][0])[:limit]:
        print("  %-40s %6d 张  %7.1f MB" % (g, n, s / 1048576))
    if len(buckets) > limit:
        print("  ... 还有 %d 组未显示" % (len(buckets) - limit))
    print("（用时 %.1fs，没有解压任何文件）" % (time.time() - t0))
    return buckets


# ------------------------------------------------------------------ 抽样

def pick_subset(members, dest, args):
    os.makedirs(dest, exist_ok=True)
    buckets = {}
    rejected, kept = [], []
    seen_hash = {}
    used_bytes = 0
    scanned = 0
    t0 = time.time()

    for rel, size, opener in members:
        low = rel.lower()
        if not low.endswith(IMG_EXT + HEIC_EXT):
            continue
        scanned += 1
        if scanned > args.scan_limit:
            print("  [i] 已扫描 %d 张，到达 --scan-limit，停止" % args.scan_limit)
            break

        if scanned % 500 == 0:
            print("  扫描 %d 张，已收 %d 张 / %.0f MB"
                  % (scanned, len(kept), used_bytes / 1048576), flush=True)

        try:
            data = opener()
        except Exception as e:
            rejected.append((rel, "读取失败: %s" % e))
            continue

        meta = read_exif(data)
        ok, why = qc(meta, size, args)
        if not ok:
            rejected.append((rel, why))
            continue

        g = group_of(rel, meta, args.group_by)
        if g not in buckets:
            if len(buckets) >= args.models:
                continue            # 机型已满，跳过
            buckets[g] = 0
        if buckets[g] >= args.per_model:
            continue
        if used_bytes + size > args.max_mb * 1048576:
            continue

        h = hashlib.sha1(data).hexdigest()
        if h in seen_hash:
            rejected.append((rel, "重复文件（与 %s 相同）" % seen_hash[h]))
            continue
        seen_hash[h] = rel

        out_name = safe_name(g, rel)
        # 不同个体设备下常常都有 IMG_0001.jpg，重名要自动加序号
        base, ext = os.path.splitext(out_name)
        k = 1
        while os.path.exists(os.path.join(dest, out_name)):
            out_name = "%s_%d%s" % (base, k, ext)
            k += 1
        with open(os.path.join(dest, out_name), "wb") as f:
            f.write(data)

        buckets[g] += 1
        used_bytes += size
        kept.append({
            "file": out_name, "group": g,
            "make": meta["make"], "model": meta["model"],
            "software": meta["software"], "datetime": meta["datetime"],
            "w": meta["w"], "h": meta["h"],
            "kb": round(size / 1024, 1), "sha1_8": h[:8],
        })

        if len(kept) % 20 == 0:
            print("  已收 %d 张 / %.0f MB（%.0fs）"
                  % (len(kept), used_bytes / 1048576, time.time() - t0), flush=True)

        if all(v >= args.per_model for v in buckets.values()) and len(buckets) >= args.models:
            print("  所有机型都已抽满 %d 张，提前结束" % args.per_model)
            break

    write_csv(os.path.join(dest, "_manifest.csv"), kept)
    write_csv(os.path.join(dest, "_rejected.csv"),
              [{"file": a, "reason": b} for a, b in rejected])

    print()
    print("=" * 62)
    print("扫描 %d 张，合格收下 %d 张，淘汰 %d 张，共 %.1f MB"
          % (scanned, len(kept), len(rejected), used_bytes / 1048576))
    for g, n in buckets.items():
        print("  %-36s %3d 张" % (g, n))
    if rejected:
        reasons = {}
        for _, why in rejected:
            key = why.split("（")[0]
            reasons[key] = reasons.get(key, 0) + 1
        print()
        print("淘汰原因分布：")
        for k, v in sorted(reasons.items(), key=lambda kv: -kv[1]):
            print("  %-28s %4d" % (k, v))
    print()
    print("输出目录 %s" % os.path.abspath(dest))
    print("清单 %s" % os.path.join(os.path.abspath(dest), "_manifest.csv"))
    print("=" * 62)
    return kept


def write_csv(path, rows):
    if not rows:
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            f.write("file\n")
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


# ------------------------------------------------------------------ 入口

def manual_hint():
    print("""
[!] 找不到 --src 指向的东西。

Daxing 的官方下载在百度网盘，脚本拿不到（分享链接必须登录，大文件还必须
用客户端）。手动取一次就行：

  1. 打开  https://pan.baidu.com/s/1bXfgR1bX7qQvD5LcXyTjfA?pwd=2024
     提取码 2024
  2. 只挑 2~3 个机型的文件夹「保存到网盘」，别整包下 —— 43400 张几十 GB，
     非会员限速会下到明年
  3. 用百度网盘客户端下载到本地任意目录
  4. 如果拿到的是压缩包，右键「全部解压缩」；解不开就装个 7-Zip
  5. 重新跑：
       python vendor/daxing_fetch.py --src "解压出来的目录" --models 3 --per-model 30

    想先看看里面有什么，加 --list，只统计不解压。

没有网盘会员、或者懒得等，用自己手机拍一组更省事：
  把照片（用数据线或 QQ 文件传输，别走微信）放到一个目录，
  python vendor/daxing_fetch.py --src "那个目录" --dest samples/eval/real_mine
""")


def main(argv):
    ap = argparse.ArgumentParser(
        description="Daxing 子集抽取 + 解包 + EXIF 质检",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=False, help="数据源：目录 / zip / rar / 7z")
    ap.add_argument("--dest", default="samples/eval/real_daxing", help="输出目录")
    ap.add_argument("--list", action="store_true", help="只统计清单，不复制")
    ap.add_argument("--models", type=int, default=3, help="保留前 N 个机型")
    ap.add_argument("--per-model", type=int, default=30, help="每个机型最多几张")
    ap.add_argument("--max-mb", type=float, default=800, help="输出总大小上限 MB")
    ap.add_argument("--min-side", type=int, default=1600, help="长边最小像素")
    ap.add_argument("--group-by", choices=("model", "dir", "file"), default="model",
                    help="分组方式：model=按 EXIF 型号 / dir=按目录名 / file=按文件名前缀")
    ap.add_argument("--strict-software", action="store_true",
                    help="额外要求 Software 字段为空/版本号/含厂商名（会误杀部分 iPhone 原图）")
    ap.add_argument("--scan-limit", type=int, default=4000,
                    help="最多扫描多少张就停（防止几十 GB 全解）")
    ap.add_argument("--keep-tmp", action="store_true",
                    help="保留解压临时目录，不自动删")
    args = ap.parse_args(argv[1:])

    if not args.src:
        manual_hint()
        return 1

    kind, path = detect_source(args.src)
    if kind is None:
        manual_hint()
        return 1

    print("源类型: %s   %s" % (kind, os.path.abspath(path)))

    tmp = None
    try:
        if kind == "dir":
            members = iter_dir(path)
        elif kind == "zip":
            members = iter_zip(path)
        else:
            tmp = os.path.join(os.path.dirname(os.path.abspath(path)) or ".",
                               "_daxing_tmp")
            got = extract_archive(path, kind, tmp)
            if got is None:
                return 1
            members = iter_dir(got)

        if args.list:
            list_only(members)
            return 0

        pick_subset(members, args.dest, args)
        return 0
    finally:
        if tmp and os.path.isdir(tmp) and not args.keep_tmp:
            print("[*] 清理临时解压目录 %s（要保留加 --keep-tmp）" % tmp)
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
