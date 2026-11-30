# -*- coding: utf-8 -*-
"""分段并行下载器（支持断点续传）。

这台机器对外是「按连接限速」（单连接 ~14 KB/s），所以用多连接分段并发把总带宽拉起来。
但长连接一定会被掐断，所以每一段都要能从中断的地方接着下，而不是整段重来。

用法:
    python vendor/fetch_weights.py [URL] [输出路径] [连接数]

特性:
    * 每段独立检查已有 .part 大小，从断点续传（Range: bytes=s+got-e）
    * 单次请求超时压到 120s，避免一个死连接卡 15 分钟
    * 单个分片最多重试 8 次，指数退避
    * 合并前逐个校验分片大小，总大小 + zip 完整性双重校验
"""
import concurrent.futures as cf
import os
import sys
import time
import urllib.request
import zipfile

# 用法: python vendor/fetch_weights.py [URL] [输出路径] [连接数]
_URL = "https://www.grip.unina.it/download/prog/TruFor/TruFor_weights.zip"
_OUT = "vendor/TruFor_weights.zip"
URL = sys.argv[1] if len(sys.argv) > 1 else _URL
OUT = sys.argv[2] if len(sys.argv) > 2 else _OUT
N = int(sys.argv[3]) if len(sys.argv) > 3 else 24
TMP = os.path.join(os.path.dirname(OUT) or ".", "_parts")
UA = {"User-Agent": "Mozilla/5.0"}
SOCK_TIMEOUT = 120
MAX_TRY = 8


def head_size():
    req = urllib.request.Request(URL, headers=UA, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Length"])


def fetch(args):
    """下载第 i 段；如果 .part 已有内容，从断点继续。"""
    i, s, e = args
    path = os.path.join(TMP, f"{i:02d}.part")
    exp = e - s + 1

    for attempt in range(MAX_TRY):
        got = os.path.getsize(path) if os.path.exists(path) else 0
        if got == exp:
            return i, got
        if got > exp:            # 上次写坏了，丢掉重来
            os.remove(path)
            got = 0
        try:
            req = urllib.request.Request(
                URL, headers={**UA, "Range": f"bytes={s + got}-{e}"})
            with urllib.request.urlopen(req, timeout=SOCK_TIMEOUT) as r, \
                    open(path, "ab" if got else "wb") as f:
                while True:
                    chunk = r.read(1 << 16)
                    if not chunk:
                        break
                    f.write(chunk)
        except Exception as ex:
            wait = min(20, 2 * (attempt + 1))
            print(f"  分片{i} 第{attempt + 1}次中断（{type(ex).__name__}），"
                  f"{wait}s 后续传", flush=True)
            time.sleep(wait)
            continue

        if os.path.getsize(path) == exp:
            return i, exp
        print(f"  分片{i} 只拿到 {os.path.getsize(path)}/{exp}，续传", flush=True)
        time.sleep(1)

    return i, -1


def main():
    os.makedirs(TMP, exist_ok=True)
    total = head_size()
    chunk = (total + N - 1) // N
    jobs = []
    for i in range(N):
        s = i * chunk
        e = min(s + chunk - 1, total - 1)
        jobs.append((i, s, e))

    # 续传场景下先把已有的算进去，进度条才不骗人
    have = 0
    for i, s, e in jobs:
        p = os.path.join(TMP, f"{i:02d}.part")
        if os.path.exists(p):
            have += min(os.path.getsize(p), e - s + 1)
    print(f"远端 {total / 1048576:.1f} MB，切 {N} 段，本地已有 {have / 1048576:.1f} MB",
          flush=True)

    t0 = time.time()
    ok = 0
    with cf.ThreadPoolExecutor(max_workers=N) as ex:
        futs = {ex.submit(fetch, j): j[0] for j in jobs}
        last = 0
        for f in cf.as_completed(futs):
            i, got = f.result()
            if got > 0:
                ok += 1
            now = sum(os.path.getsize(os.path.join(TMP, x))
                      for x in os.listdir(TMP) if x.endswith(".part"))
            if time.time() - last > 15 or ok == N:
                el = max(time.time() - t0, 1e-6)
                print(f"  {now / 1048576:6.1f}/{total / 1048576:.0f} MB  "
                      f"{(now - have) / el / 1024:5.0f} KB/s  "
                      f"已完成 {ok}/{N} 段  用时 {el:.0f}s", flush=True)
                last = time.time()

    if ok != N:
        print(f"失败：只有 {ok}/{N} 段完整，分片保留在 {TMP}，重跑本脚本会续传")
        return 1

    with open(OUT, "wb") as w:
        for i in range(N):
            with open(os.path.join(TMP, f"{i:02d}.part"), "rb") as r:
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    w.write(b)

    size = os.path.getsize(OUT)
    print(f"合并完成 {size / 1048576:.1f} MB，总耗时 {time.time() - t0:.0f}s")
    if size != total:
        print(f"大小不符：{size} != {total}")
        return 1
    if OUT.lower().endswith(".zip"):
        try:
            bad = zipfile.ZipFile(OUT).testzip()
            print("zip 校验:", "损坏 " + str(bad) if bad else "OK")
        except Exception as e:
            print("zip 打不开:", e)
            return 1

    for i in range(N):
        os.remove(os.path.join(TMP, f"{i:02d}.part"))
    os.rmdir(TMP)
    print("临时分片已清理")
    return 0


if __name__ == "__main__":
    sys.exit(main())
