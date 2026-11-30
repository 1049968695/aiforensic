# -*- coding: utf-8 -*-
"""
dl_hf.py —— 从 hf-mirror 分片下载模型文件到工作区（断点续传）

为什么不直接用 transformers 的 from_pretrained：
  它默认把缓存写到 C:/Users/<user>/.cache/huggingface，
  那个目录在工作区之外，会被安全策略拦下（PermissionError）。
  这里改成自己下到 vendor/hf/<repo>/，然后用本地路径加载，完全不碰 .cache。

hf-mirror 的 resolve CDN 支持 Range 请求，所以可以 8 路并发 + 断点续传。
"""

import os
import sys
import time
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE = "https://hf-mirror.com"
import _bootstrap  # noqa: F401
from aiforensic.config import HF_MODELS

ROOT = str(HF_MODELS)
PARTS = 8
CHUNK = 4 << 20          # 每片 4MB
RETRY = 6


def head_size(url):
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=30) as r:
        return int(r.headers.get("Content-Length", 0))


def fetch_range(url, start, end, path):
    """下载 [start, end] 到 path，已存在的部分跳过。"""
    want = end - start + 1
    for attempt in range(RETRY):
        # 每次重试都要重新量已下载字节数。
        # 踩过的坑：原来只在函数入口算一次 have，一旦中途断流，part 文件里已经
        # 追加了一部分数据，重试时又从旧的 have 开始请求，同一段被重复 append，
        # 分片被撑大，拼接后的 safetensors 中段错位 —— 表现是模型能加载、
        # 但所有输出都接近 0.5（在瞎猜）。截断文件救不回来，因为错位在中间。
        have = os.path.getsize(path) if os.path.exists(path) else 0
        if have > want:
            # 上一次写多了，截到正确长度，避免污染拼接
            with open(path, "r+b") as fh:
                fh.truncate(want)
            have = want
        if have >= want:
            return path
        try:
            req = urllib.request.Request(url, headers={
                "Range": "bytes=%d-%d" % (start + have, end)})
            with urllib.request.urlopen(req, timeout=120) as r, \
                    open(path, "ab") as fh:
                # 服务端可能忽略 Range 返回整个文件（200），那会一次写爆分片。
                # 只允许写到本分片该有的长度。
                remain = want - have
                while remain > 0:
                    buf = r.read(min(1 << 16, remain))
                    if not buf:
                        break
                    fh.write(buf)
                    remain -= len(buf)
            if os.path.getsize(path) >= want:
                return path
        except Exception as e:
            wait = 2 ** attempt
            print("    重试 %d/%d: %s" % (attempt + 1, RETRY, str(e)[:70]), flush=True)
            time.sleep(wait)
    return path


def download(repo, fname):
    outdir = os.path.join(ROOT, repo.replace("/", "__"))
    os.makedirs(outdir, exist_ok=True)
    final = os.path.join(outdir, fname.replace("/", "_"))
    if os.path.exists(final) and os.path.getsize(final) > 0:
        # 已完整下载过
        try:
            total = head_size("%s/%s/resolve/main/%s" % (BASE, repo, fname))
            if os.path.getsize(final) == total:
                print("  已存在，跳过 %s (%.1f MB)" % (fname, total / 1e6))
                return final
        except Exception:
            pass

    url = "%s/%s/resolve/main/%s" % (BASE, repo, fname)
    total = head_size(url)
    if total <= 0:
        print("  !! 拿不到大小: %s" % url)
        return None
    print("  %s  %.1f MB" % (fname, total / 1e6), flush=True)

    nparts = min(PARTS, max(1, total // (2 << 20)))
    span = total // nparts
    jobs = []
    for i in range(nparts):
        s = i * span
        e = total - 1 if i == nparts - 1 else (i + 1) * span - 1
        jobs.append((s, e, final + ".part%d" % i))

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=nparts) as ex:
        list(ex.map(lambda a: fetch_range(url, a[0], a[1], a[2]), jobs))

    with open(final, "wb") as out:
        for _, _, p in jobs:
            if not os.path.exists(p):
                print("  !! 分片缺失 %s" % p)
                return None
            with open(p, "rb") as fh:
                while True:
                    b = fh.read(1 << 20)
                    if not b:
                        break
                    out.write(b)
    got = os.path.getsize(final)
    for _, _, p in jobs:
        os.remove(p)
    if got != total:
        # 拼出来大小不对就直接删掉，绝不留一个"能加载但输出全是 0.5"的假文件
        print("  !! 大小不符 %d != %d，已删除" % (got, total))
        os.remove(final)
        return None
    print("  完成 %.1f MB / %.1f MB  用时 %.0fs" % (got / 1e6, total / 1e6, time.time() - t0))
    return final


MODELS = [
    ("Ateeqq/ai-vs-human-image-detector",
     ["config.json", "preprocessor_config.json", "model.safetensors"]),
    ("umm-maybe/AI-image-detector",
     ["config.json", "preprocessor_config.json", "pytorch_model.bin"]),
    ("Organika/sdxl-detector",
     ["config.json", "preprocessor_config.json", "model.safetensors"]),
    ("Nahrawy/AIorNot",
     ["config.json", "preprocessor_config.json", "pytorch_model.bin"]),
    ("haywoodsloan/ai-image-detector-deploy",
     ["config.json", "preprocessor_config.json", "model.safetensors"]),
]


def main():
    for repo, files in MODELS:
        print("[%s]" % repo, flush=True)
        for f in files:
            try:
                download(repo, f)
            except Exception as e:
                print("  失败 %s: %s" % (f, e))


if __name__ == "__main__":
    main()
