# tools/ —— 一次性资源获取

模型权重与数据集都**不进版本库**。这里放获取它们的脚本，让整个环境可复现。

跑完一次就不用再管了。所有脚本都会读 `aiforensic/config.py` 解析出的路径，
所以先把 `AIFORENSIC_DATA` 指对（或把数据放在仓库上一级）。

---

## fetch_trufor_weights.py

分段并发下载 + 断点续传。之所以要自己写：某些网络环境对单连接限速很狠
（实测 14 KB/s），但允许并发连接，多段并下能把带宽拉起来；而长连接一定会被掐，
所以每段都要能从中断处接着下。

```bash
python tools/fetch_trufor_weights.py <URL> <输出路径> [连接数]
```

权重文件名应为 `trufor.pth.tar`，放到 `<DATA>/vendor/weights/`。

## fetch_hf_models.py

从 hf-mirror 下载三个检测器到 `<DATA>/vendor/hf/<repo>/`。

不走 `from_pretrained` 的原因：它默认把缓存写到用户目录下的 `.cache/huggingface`，
那个位置在一些受限环境里会被安全策略拦下（PermissionError）。这里改成自己下到工作区，
再用本地路径加载，完全不碰 `.cache`。

```bash
python tools/fetch_hf_models.py
```

## fetch_aiart.py

批量拉 AI 生成图到 `<DATA>/vendor/AIArt/`。

不走 `snapshot_download` 的原因：它第一步要调 API 拿 revision，而镜像站的 API
按共享 IP 限流（很低的配额），并发下载时容易撞 429。这里改成读本地缓存的文件树，
直接打 CDN 地址，既不碰 API 又能断点续传。

```bash
python tools/fetch_aiart.py
```

## unpack_cocoglide.py

解包 CocoGlide 并统一命名成 `<id>.png`。

原始压缩包里三个目录的命名规则互不一致：

```
real/dining table_114871.png
fake/glide_inpainting_val2017_114871_up.png
mask/dining table_114871_mask.png
```

脚本按 COCO 图像 id 对齐，重命名成同一套名字，这是「严格配对」的前提——
没有这个名字对齐，就算不出真图与篡改图的一一对应关系。

```bash
python tools/unpack_cocoglide.py [zip路径] [输出目录]
```

## fetch_daxing.py

Daxing（IEEE Access 2019）是 43400 张手机直出原图，90 台手机 / 22 个型号 / 5 个品牌，
作者声明全部直接从手机拷贝、无任何后处理。

它的官方下载在百度网盘，分享链接必须登录账号、大文件必须用客户端，
所以脚本**不碰下载环节**——你手动存下来，脚本负责后面全部脏活：子集抽取、解包、EXIF 质检。

```bash
python tools/fetch_daxing.py --src "解压出来的目录" --models 3 --per-model 30
```

---

## 注意

- 这些脚本都会往 `<DATA>` 下写文件，先确认 `python cli.py --check` 里的「数据根」指向正确
- 下载会消耗大量流量（合计约 2.6 GB）
- **权重与数据的许可各不相同，TruFor 是非商业研究许可**，详见 `../NOTICE`
