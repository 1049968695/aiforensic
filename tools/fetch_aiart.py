# -*- coding: utf-8 -*-
"""从镜像站批量拉 AI 生成图。

不走 huggingface_hub 的 snapshot_download —— 它第一步要调 API 拿 revision，
而 hf-mirror 的 API 是共享 IP 限流的（10000 次/5 分钟），并发下载时很容易
撞 429。这里改成：读本地缓存的 tree 列表，直接打 resolve 的 CDN 地址，
既不碰 API 又能断点续传。
"""
import concurrent.futures as cf
import json
import os
import sys
import time
import urllib.parse
import urllib.request

TREE = "out/_t.json"
BASE = "https://hf-mirror.com/datasets/Hemg/AI-Generated-vs-Real-Images-Datasets/resolve/main/"
import _bootstrap  # noqa: F401
from aiforensic.config import AIART

DEST = str(AIART)
PREFIX = "AiArtData/"
WORKERS = 5
UA = {"User-Agent": "Mozilla/5.0"}


def load_list():
    d = json.load(open(TREE, encoding="utf-8"))
    fs = [x for x in d if x.get("type") == "file"
          and x["path"].startswith(PREFIX)
          and x["path"].lower().endswith((".jpg", ".jpeg", ".png", ".webp"))]
    return sorted(fs, key=lambda x: x["path"])


def fetch(item):
    rel = item["path"][len(PREFIX):]
    name = os.path.basename(rel)
    dst = os.path.join(DEST, name)
    if os.path.exists(dst) and os.path.getsize(dst) > 1024:
        return name, "skip"
    url = BASE + urllib.parse.quote(item["path"])
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=90) as r:
                data = r.read()
            if len(data) < 1024:
                raise IOError("内容过短 %d" % len(data))
            with open(dst, "wb") as f:
                f.write(data)
            return name, "ok"
        except Exception as e:
            if attempt == 3:
                return name, "fail:%s" % type(e).__name__
            time.sleep(2 + attempt * 3)
    return name, "fail"


def main():
    os.makedirs(DEST, exist_ok=True)
    items = load_list()
    print("待下载 %d 张，共 %.1f MB" % (len(items), sum(i.get("size", 0) for i in items) / 1e6), flush=True)
    t0 = time.time()
    done = fail = skip = 0
    with cf.ThreadPoolExecutor(max_workers=WORKERS) as ex:
        for name, st in ex.map(fetch, items):
            if st == "ok":
                done += 1
            elif st == "skip":
                skip += 1
            else:
                fail += 1
                if fail <= 5:
                    print("  失败 %s (%s)" % (name[:40], st), flush=True)
            n = done + skip + fail
            if n % 50 == 0:
                print("  %d/%d  新下 %d 跳过 %d 失败 %d  %.0fs"
                      % (n, len(items), done, skip, fail, time.time() - t0), flush=True)
    print("完成：新下 %d，跳过 %d，失败 %d，用时 %.0fs" % (done, skip, fail, time.time() - t0))


if __name__ == "__main__":
    main()
