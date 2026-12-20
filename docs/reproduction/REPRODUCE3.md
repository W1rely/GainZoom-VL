# 第三轮复现步骤

使用归档中的原始记录，无需重新租卡即可运行模型训练、评估与审计。请在解压后的副本运行，脚本会覆盖同名输出。只加载可信来源的 pickle 权重。原始环境为 Windows Python 3.13.5，NumPy 2.5.5，scikit-learn 1.10.0。评估冻结的 V2 权重来自第二轮存档。

```powershell
python -m pip install numpy==2.5.5 scikit-learn==1.10.0
python risk3.py fit
python risk3.py evaluate
python audit3.py
```

服务器再生成记录需要原有 weights 目录与 chart.parquet。使用服务器 env 环境，第二轮记录 batch.jsonl 和 spectral.jsonl 必须保留。运行 python fresh_spec.py 和 python fresh.py 24。后者按 fresh.jsonl 的完整行数续跑，完整复跑请另建目录。fresh_spec.jsonl 包含余下 4433 条的低清频谱，评估只读取过滤后的 2232 个 ID。两轮均冻结 Qwen3-VL-4B-Instruct。视觉基座不打包。训练分片和依赖版本见服务器记录。

policy3.json 保存固定门槛与折外选择过程，router_v3.pkl 保存所有风险惩罚共用的三个分类器。改变 λ 只改变打分，无需重复训练。主门槛是无参数规则。decisions3.csv 的 skip、veto、accept 分别表示未请求高清、请求后保留原答、请求后采纳高清。pred_fix 和 pred_harm 是 V3 估计的联合概率。输出 results3.json 中区间为相对于 confidence 的逐题率差，乘 100 得百分点。实验为离线回放，真实推理为全部题目生成两份答案，预算仅用于模拟部署决策。

服务器使用 PyTorch 2.8.0+cu128、Transformers 4.57.3、Pillow 11.3.0、PyArrow 26.0.1。chart.parquet SHA256 为 169979f8a8c64ba93ac1be22916bf9b49c9c2e4c57f5c0104e6f671f2aacd83a。补充实验运行 python explore3.py，gate_oof.pkl 保存折模型以及不用于本轮评估的全量重训模型。请勿把重训模型在相同数据上的结果报告为折外指标。
