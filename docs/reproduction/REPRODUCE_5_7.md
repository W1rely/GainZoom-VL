# GainZoom-VL 第五至七轮复现与归档

## 本地离线复算

在归档副本中解压后运行。脚本会重写同名汇总表。参考分析环境 Windows Python 3.13.5、NumPy 2.5.5、PyTorch 2.16.0、scikit-learn 1.10.0。只复算不需要 GPU。对早期实验，归档保留图像摘要清单用于跨轮排重，不必保留原始答案。

```powershell
python score57.py doc2 doc3 chart5
python audit57.py
```

results_5_7.json 保存各策略正确数、纠错、改错、视觉词元总数和 5000 次分组重采样的区间。区间以比例表示。doc2、doc3、chart5 分别对应 V5 开发、V6 文档验证、V7 图表迁移。*_loc.jsonl 含坐标、原图尺寸、实际裁剪像素框、问题、标签和生成结果。*_ab.jsonl 的两个数分别为两种候选顺序下的选项 A 减 B 的 logit。*_decisions.csv 中正 margin 取整页，负值取裁剪，平局保留整页。*_extra.jsonl 为补充裁剪。extra5.csv 对照来源与坐标，extra5.json 保存统计。*_loc 的 high 指 1024 词元目标，low 在本轮指 512，不能直接和前轮 256 混用。置信度是含首个 EOS 的平均最大生成概率。准确率以题为单位。DocVQA 忽略大小写、合并空白后精确匹配，并另报近似 ANLS；ChartQA 数值容忍 5%，其余使用规范化文本匹配。区间只反映评估集按来源抽样的不确定性。

## 服务器复现实验

在 项目根目录 激活 env。参考 Linux Python 3.12.3、torch 2.8.0+cu128、transformers 4.57.3、pillow 11.3.0、pyarrow 26.0.1。请使用新目录以免训练覆盖检查点。Qwen/Qwen3-VL-4B-Instruct 放 weights，数据与基座权重 SHA256 见 data57.sha256。原始分片和冻结基座另存于服务器。DocVQA 取 lmms-lab-encoder/DocVQA 的 DocVQA/validation-00002-of-00006.parquet 和 validation-00003-of-00006.parquet，命名 doc2.parquet 与 doc3.parquet。ChartQA 取 HuggingFaceM4/ChartQA 的 data/train-00001-of-00003-7302bae5e425bbc7.parquet，命名 chart5.parquet。排重依赖 source4.json 和早期记录或摘要。对应的线上脚本按已有行数续跑，全量复现实验请使用不含输出 JSONL 的新目录。

```bash
python -u loc5.py
python -u prefer6.py fit
python -u prefer6.py doc3 chart5
python -u extra5.py doc2 doc3 chart5
```

训练使用 AdamW，学习率 0.0001，权重衰减 0.01，每步 4 对，梯度裁剪 1，单轮随机顺序见 pairs6.json。冻结模型及适配器均使用 eval 模式，训练时仅启用适配器梯度。adapter6_first.pt 和 adapter6.pt 为自定义 PyTorch 增量权重，不能直接用 PEFT 加载。载入方式见 prefer6.py。验证时仅对答案冲突样本进行两次顺序相反的二选一读取，每次提供完整缩略图与局部。成本包含生成定位点、候选答案和两次判别的视觉词元，不包含文本、预处理和实际延迟。*_ab 中冻结和 LoRA 各自独立计费。V5 与 V5b 无可学习权重，采用相同冻结基座和固定提示。V7 不进行新训练。

