# GainZoom-VL

**问题引导的视觉证据定位与自适应分辨率研究** · Qwen3-VL-4B-Instruct · DocVQA / ChartQA

给定有限的视觉 Token，应该读整页、定位局部，还是让模型在两份回答中再选一次？七轮实验表明，问题引导定位能改善局部阅读，但在本次文档验证中，相近视觉预算下的高清整页仍多答对 44 题。偏好微调没有带来稳定增益。

## 主要结果

表中为答对题数及准确率。文档按规范化精确匹配，图表按宽松匹配。两列只在各自数据集内部比较。

| 方法 | DocVQA · 384 题 | ChartQA · 256 题 |
|---|---:|---:|
| 固定中心裁剪 | 103 · 26.82% | 45 · 17.58% |
| 问题引导裁剪 | 266 · 69.27% | 86 · 33.59% |
| 问题引导裁剪，兼容框坐标 | 285 · 74.22% | 86 · 33.59% |
| 512 视觉 Token 整页 | 300 · 78.13% | **236 · 92.19%** |
| 1024 视觉 Token 整页 | **329 · 85.68%** | **236 · 92.19%** |
| 冻结选择器 | 319 · 83.07% | 211 · 82.42% |
| LoRA 选择器 | 319 · 83.07% | 210 · 82.03% |

- **定位有效。** 兼容边界框后，文档多答对 19 题，提升 4.95 个百分点，按来源配对重采样的 95% 区间为 [2.71, 7.51]。交换不同文档的坐标后仅答对 103 题。此项衡量下游阅读效果，未测人工框 IoU。
- **整页更划算。** 定位加裁剪共消耗 393879 个视觉 Token，高清整页 391151 个。两种选择器各用 858653 个。计数只覆盖视觉输入，不等价于实际延迟。
- **微调没有胜出。** 119 对偏好样本、30 步更新、327680 个可训练参数。文档最终选择没有变化，图表仅改变一题且改错。图表场景应优先保留全局信息。

这些结果来自项目内部划分，并非官方测试集分数。V5b 的框解析为独立补充实验，未回填 V6 训练。未排除基座预训练数据重叠，也未做多种子验证。

## 七轮实验索引

| 轮次 | 主要观察 | 证据 |
|---|---|---|
| V1 · 分辨率预实验 | 500 题上高清修复 41 题，改错 15 题 | [原始汇总](results/v1-v2/eval500.txt) |
| V2 · 净收益预测 | 807 道留出题，主方案 606 题正确，置信度基线 607 题 | [报告](docs/reports/REPORT.md) · [决策](docs/decisions/DECISIONS.md) |
| V3 · 风险路由 | 2232 道新题，少改错 4 题，但也少纠正 6 题 | [报告](docs/reports/REPORT_V3.md) · [决策](docs/decisions/DECISIONS_V3.md) · [表格](results/v3/table3.csv) |
| V4 · 局部证据 | 854 题上局部核验答对 666 题，同 Token 上限整页答对 707 题 | [报告](docs/reports/REPORT_V4.md) · [决策](docs/decisions/DECISIONS_V4.md) · [表格](results/v4/doc4_table.csv) |
| V5–V7 · 定位、LoRA、迁移 | 512 题开发，384 题文档验证，256 题图表迁移 | [报告](docs/reports/REPORT_5_7.md) · [决策](docs/decisions/DECISIONS_5_7.md) · [表格](results/v5-v7/table_5_7.csv) |

## 使用

运行以下命令可在 Python 3.11 以上核对汇总结果，无需 GPU 或数据集。

```bash
python prepare_run.py review
cd runs/review
python verify_results.py
```

模型推理参考 Linux、A800、PyTorch 2.8.0+cu128、Transformers 4.57.3。准备 [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)、[DocVQA](https://huggingface.co/datasets/lmms-lab-encoder/DocVQA) 和 [ChartQA](https://huggingface.co/datasets/HuggingFaceM4/ChartQA) 后，按 [V5–V7 复现说明](docs/reproduction/REPRODUCE_5_7.md) 运行。数据及基座摘要见 [data57.sha256](checksums/data57.sha256)。

## 文件导航

| 目录 | 内容 |
|---|---|
| [docs/reports](docs/reports) | 分轮报告 |
| [docs/decisions](docs/decisions) | 研究决策 D01–D17 |
| [docs/reproduction](docs/reproduction) | 实验环境与复现步骤 |
| [src](src) | 训练、推理、评估及审计脚本 |
| [results](results) | 按轮次整理的 CSV、JSON 和指标 |
| [checkpoints](checkpoints) | 模型权重 |
| [data](data) | 数据索引与排重信息 |
| [logs](logs) | 运行记录 |
| [checksums](checksums) | 原始实验文件校验清单 |

复现文档中的脚本和数据文件均以生成的运行目录为基准。每次使用新的目录名，避免覆盖旧实验。基座和原始图片需另行准备。V6 适配器需按 [prefer6.py](src/prefer6.py) 加载。

本发布版省略逐题原始记录、pickle 权重和服务器工具。汇总核查可独立运行。完整离线复算需要本地归档。
