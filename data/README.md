# 数据目录

本目录**只放说明**。实际数据体积较大（约 2.6 GB），不进版本库。

## 期望的结构

数据默认从**仓库的上一级目录**读取（`aiforensic/config.py` 的 `DATA`），
也可以任意搬走，用环境变量指过去：

```bash
set AIFORENSIC_DATA=D:\forensic-data      # Windows
export AIFORENSIC_DATA=/data/forensic     # Linux / macOS
```

目录结构：

```
<DATA>/
├── vendor/
│   ├── TruFor/                     # TruFor 源码（test_docker/src）
│   ├── weights/
│   │   └── trufor.pth.tar          # 约 269 MB
│   ├── hf/                         # 三个 HuggingFace 模型，约 1.9 GB
│   │   ├── Ateeqq__ai-vs-human-image-detector/
│   │   ├── umm-maybe__AI-image-detector/
│   │   └── haywoodsloan__ai-image-detector-deploy/
│   ├── CocoGlide/
│   │   ├── real/                   # 512 张原图
│   │   ├── fake/                   # 512 张 GLIDE 重绘版
│   │   └── mask/                   # 512 张真值掩码
│   └── AIArt/                      # 538 张 AI 生成图
└── samples/
    └── eval/                       # 评测样本，子目录名即类别
        ├── real/                   # 真实照片
        ├── ai/                     # AI 生成
        ├── forge/                  # 篡改
        ├── mask/                   # 对应真值
        ├── real_hd/                # 高清真图
        ├── real_pair/              # 配对原图
        ├── real_pair_wx/           # 同图的微信压缩版
        └── real_wx/                # 微信转发图
```

## 每份数据从哪来

| 数据 | 获取方式 | 对应脚本 |
| :-- | :-- | :-- |
| TruFor 源码与权重 | 从 [GRIP-UNINA/TruFor](https://github.com/GRIP-UNINA/TruFor) 下载 | `tools/fetch_trufor_weights.py` |
| 三个检测器模型 | 从 HuggingFace（或 hf-mirror）下载 | `tools/fetch_hf_models.py` |
| AIArt | 镜像站批量拉取 | `tools/fetch_aiart.py` |
| CocoGlide | 解包官方压缩包并统一命名 | `tools/unpack_cocoglide.py` |
| 手机直出原图 | Daxing 数据集子集抽取 | `tools/fetch_daxing.py` |
| 微信转发图 | **需自己采集**：把原图经微信正常发送一遍再保存 | — |

## 关于微信样本

这一组没法脚本化生成，因为要的是真实传播链路的效果：微信普通发送会重编码 JPEG、
剥离大部分 EXIF，且不同版本的处理参数不同。做法是：

1. 在手机上打开微信，正常「发送」原图给任意联系人（**不要用「原图」选项**）
2. 保存收到的图
3. 放进 `samples/eval/real_wx/`，文件名与原图对应（便于配对分析）

实测这一组的处理会把噪声 σ 从 1.370 降到 0.777、块效应从 1.296 升到 1.981——
正好是「压缩类特征被抬高、噪声类特征被削弱」，所以它是检验误报的关键裁判。

## 数据集用法约定

- `samples/eval/<类别>/` 的**目录名即类别**，`eval_batch.py` 按目录扫描，跳过 `mask/` 与 `_` 开头的目录
- `real_pair/` 与 `real_pair_wx/` 必须**同名**，才能算压缩前后的指标漂移
- 外部检验集（微信 41 张、手机 9 张）**只做检验，不参与训练与调参**，这条是评测可信度的前提
