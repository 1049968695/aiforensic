# -*- coding: utf-8 -*-
"""解包 CocoGlide，并统一命名成 <id>.png。

CocoGlide 是 TruFor 论文用的公开评测集：512 张 MS COCO 真实照片，
每张都用 GLIDE 做过一次局部重绘（inpainting），附 GT 掩码。

原始压缩包里三个目录的命名规则互不一致:

    real/dining table_114871.png
    fake/glide_inpainting_val2017_114871_up.png
    mask/dining table_114871_mask.png

只有 COCO 的 image id 是三者共同的主键，所以这里按 table.csv 的对应关系
全部重命名成 <id>.png，后面 eval_batch.py 才能靠同名去配 GT 掩码。

用法:
    python vendor/unpack_cocoglide.py [zip] [输出目录]
"""
import csv
import io
import os
import sys
import zipfile

import _bootstrap  # noqa: F401
from aiforensic.config import COCOGLIDE

_DEF_DEST = str(COCOGLIDE["real"].parent)
ZIP = sys.argv[1] if len(sys.argv) > 1 else _DEF_DEST + ".zip"
DEST = sys.argv[2] if len(sys.argv) > 2 else _DEF_DEST


def main():
    if not os.path.exists(ZIP):
        print("[!] 找不到 %s" % ZIP)
        return 1

    z = zipfile.ZipFile(ZIP)
    table = z.read("table.csv").decode("utf-8-sig")
    rows = list(csv.DictReader(io.StringIO(table)))
    print("table.csv 共 %d 条" % len(rows))

    for sub in ("real", "fake", "mask"):
        os.makedirs(os.path.join(DEST, sub), exist_ok=True)

    out_rows, miss = [], 0
    for r in rows:
        rid = r["real"]
        fid = r["fake"]
        mid = r["mask"]
        # 从真实图名里抠出 COCO id：<prompt>_<id>.png
        stem = os.path.splitext(os.path.basename(rid))[0]
        cid = stem.rsplit("_", 1)[-1]
        if not cid.isdigit():
            miss += 1
            continue

        for sub, src in (("real", rid), ("fake", fid), ("mask", mid)):
            try:
                data = z.read(src)
            except KeyError:
                miss += 1
                continue
            with open(os.path.join(DEST, sub, cid + ".png"), "wb") as f:
                f.write(data)
        out_rows.append((cid, r.get("prompt", "")))

    with open(os.path.join(DEST, "pairs.csv"), "w", newline="",
              encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["id", "prompt"])
        w.writerows(out_rows)

    print("解包完成: %d 组配对%s -> %s" %
          (len(out_rows), ("，%d 个异常" % miss) if miss else "", os.path.abspath(DEST)))
    for sub in ("real", "fake", "mask"):
        d = os.path.join(DEST, sub)
        n = len([x for x in os.listdir(d) if x.lower().endswith(".png")])
        mb = sum(os.path.getsize(os.path.join(d, x)) for x in os.listdir(d)) / 1048576
        print("  %-6s %4d 张  %6.1f MB" % (sub, n, mb))
    return 0


if __name__ == "__main__":
    sys.exit(main())
