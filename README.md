# NumPy OpenCLIP：用基础 NumPy 跑通 ViT-B/32 图文匹配

本项目在不借助 PyTorch、open_clip、SciPy 的前提下，用基础 NumPy 复现一个真实的 OpenCLIP ViT-B/32（151,277,313 参数），并能完成图像与文本之间的互相检索。

## 运行环境

实测版本：

- Python 3.11.18
- numpy 2.4.6
- Pillow 13.0.0

除此之外只用 Python 标准库（`math`、`json`、`argparse`、`pathlib`）。

## 目录结构

| 文件 | 行数 | 职责 | 是否含本人实现 |
| --- | ---: | --- | --- |
| `preprocess_image.py` | 31 | 图像 resize / crop / 归一化，转成 `[B,3,224,224]` | 已提供 |
| `preprocess_text.py` | 115 | 原版 BPE 编码、caption+headline 拼接、padding 到 77 | 已提供 |
| `image_encoder.py` | 220 | patchify、多头注意力、Transformer 块、图像编码 | **TODO-01~06** |
| `text_encoder.py` | 55 | 词/位置嵌入、因果注意力、EOT 池化 | **TODO-07** |
| `clip.py` | 83 | 余弦相似度、对称 CLIP 损失、排序 | **TODO-08、09** |
| `test.py` | 136 | 与教师参考比对、任意文本/图像检索 | 已提供 |

模型权重 `openclip.npz`（约 598 MB）和数据 `data.csv`（约 23 MB）不随仓库提交，恢复方法见文末。

## 实现要点

**图像编码（12 层、宽 768、12 头、MLP 3072）**

- `patchify`：`[B,3,224,224]` → `reshape(B,3,7,32,7,32)` → `transpose(0,2,4,1,3,5)` → `reshape(B,49,3072)`。轴顺序错了不会报错，只会得到错误的数。
- 注意力：`qkv = x @ in_proj_weight.T + in_proj_bias`（OpenCLIP 线性层权重是 `[out,in]`，必须转置），切成 Q/K/V 后缩放 `1/sqrt(64)`，减行最大值再 exp、按行归一化，乘 V 后合头。
- Transformer 块是 pre-norm 加两条残差：先 `x = x + attn(ln1(x))`，再 `x = x + fc2(gelu(fc1(ln2(x))))`。
- 最终取 CLS，过 `ln_post`，乘 `visual.proj`（`[in,out]`，**不转置**），再按行 L2 归一化。

**文本编码（12 层、宽 512、8 头、MLP 2048）**

- 12 层全部 `causal=True`；EOT 定位是逐行扫描第一个 49407，不能取最后一位，因为用户文本里可能含 EOT；随后取出该位置的向量、过 `text_projection`、按行归一化。

**对比目标**

- `similarity` 返回 `images @ texts.T` 的 `[N,M]` 余弦矩阵。
- `contrastive_loss` 用 `exp(logit_scale)` 缩放，对 `logits` 与它的转置各做一次「减行最大值 → exp 求和 → log(sum) − 对角线」，最后取两个方向的平均。

## 演示

`demo.py` 复用本仓库的实现（不修改任何源码），可直接运行：

```bash
python demo.py                    # 生成 demo.html：10 个用例，Top-3 候选图
python demo.py --interactive      # 实时查询：输入一句话，返回 Top-3 图片
python demo.py --limit 5          # 只用前 5 张图，启动更快
```

10 张候选图、10 个查询（5 个文本→图像、5 个图像→文本），实测 10/10 命中，余弦得分 0.74–0.81。


### 检索结果示例

每行是该用例排在第一的图片，括号内为余弦相似度：

| 用例 | 方向 | Top-1 分数 | 命中图片 |
|---|---|---:|---|
| T2I-01 | 文本→图像 | +0.777 | ![T2I-01](demo_images/n24_01dd13ff-83c5-58ce-a321-018c6ae986e5.jpg) |
| T2I-02 | 文本→图像 | +0.794 | ![T2I-02](demo_images/n24_0001e992-dc11-5150-88f8-950f63d314c1.jpg) |
| T2I-03 | 文本→图像 | +0.780 | ![T2I-03](demo_images/n24_00bce0e8-553b-5136-ac37-6ee9b80a5d11.jpg) |
| T2I-04 | 文本→图像 | +0.743 | ![T2I-04](demo_images/n24_004e0475-5158-5a31-b045-b22dd52f5fbd.jpg) |
| T2I-05 | 文本→图像 | +0.780 | ![T2I-05](demo_images/n24_0765c4df-9090-5263-89d6-609b7c035f9d.jpg) |
| I2T-01 | 图像→文本 | +0.794 | ![I2T-01](demo_images/n24_0008f3ae-3f53-53e7-8439-163c0024c186.jpg) |
| I2T-02 | 图像→文本 | +0.790 | ![I2T-02](demo_images/n24_013f8125-c120-525a-89c1-e12d6ae07bc6.jpg) |
| I2T-03 | 图像→文本 | +0.812 | ![I2T-03](demo_images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg) |
| I2T-04 | 图像→文本 | +0.778 | ![I2T-04](demo_images/n24_020d509f-5f3d-5715-8d16-acafa9d4a034.jpg) |
| I2T-05 | 图像→文本 | +0.775 | ![I2T-05](demo_images/n24_03abf0c4-9202-55fc-abf2-2e2f3427b322.jpg) |

## 结果

`python test.py --check` 的实测输出：

```
PASS: image/text embeddings agree with teacher FP32 reference
PASS: symmetric CLIP loss = 1.2921942248535493e-05
Passed 10/10 curated examples; 10 candidates;
this is not dataset accuracy.
```

5 个文本→图像与 5 个图像→文本用例全部命中。

## 局限

- 纯 NumPy 的 FP32 推理比 GPU 实现慢，20,000 张图的全量检索需要分钟级时间。
- 10 个精选用例只能证明计算正确，不能代表数据集整体准确率。
- 只做推理与目标函数计算，没有反向传播和微调。

## 恢复数据

仓库未包含模型权重与图片，可用随包脚本恢复：

```powershell
python demo_data/rebuild.py
```

恢复完整的 20,000 张数据集则用：

```powershell
python ../datasets/rebuild.py
python test.py --full-gallery --text "a person riding a bicycle"
```

## 报告

实验报告（LaTeX 源）在 `report/main.tex`，内容包括 Objectives、Overview、Implementations、Results、Discussion 五节。
