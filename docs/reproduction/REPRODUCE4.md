# 复现说明

在解压副本中运行，脚本覆盖同名输出。仅加载自己信任的 pickle。离线运行不要求 GPU 或原始文档。

```powershell
python -m pip install numpy==2.5.5 scikit-learn==1.10.0
python evidence4.py train
python evidence4.py evaluate
python evidence4.py strict
python audit4.py
```

参考环境为 Windows Python 3.13.5。doc4_policy.json 包含规则与标准化系数。doc4_blind.pkl 为去掉局部特征的分类器，doc4_visual.pkl 为局部特征版本。两者均只拟合开发分片发生正误转移的样本，未更新 Qwen 权重。主规则无可训练权重。输入依次为整页低清与高清的平均最大生成概率、最小最大概率、平均熵、最大熵、最小前两名概率差、生成长度，含首个 EOS。局部版再加两个候选的非空局部匹配指示与最大阈值化编辑相似度。只在出现答案冲突且获批高清请求时使用局部打分。概率是条件风险估计，不能解释为总体错误概率。

原始推理使用 A800、PyTorch 2.8.0+cu128、Transformers 4.57.3、Pillow 11.3.0、PyArrow 26.0.1 和服务器 weights 下的 Qwen3-VL-4B-Instruct。下载 lmms-lab-encoder/DocVQA 的 DocVQA/validation-00000-of-00006.parquet 和 validation-00001-of-00006.parquet，改名 doc0.parquet 和 doc1.parquet。SHA256 分别为 a31507f0b700ac64f3ead52057c5dc3ccfb0baadcc62bc0d19d17159f080a4d8 和 ce63ba45f11bfb4e17362f9c073984b4c6c84a0e966ba3d33a86fa285a1fb3dc。原始图像和基座另存服务器，不在压缩包内。python doc_infer.py 按已有完整记录续跑。source4.json 为 questionId 到 ucsf_document_id 映射。批大小 16，贪心解码上限 32 个新词元。batch_seconds 属于整批，不得逐题求和。

v4_0.jsonl 为开发，v4_1.jsonl 为留出候选。doc4_source 前缀代表严格来源隔离。决策表 skip 表示未追加高清，veto 为保留原答，accept 为采用高清。CSV 对所有离线候选存储诊断分数，部署时只需计算已请求分支。未发生冲突时局部得分不生效。ANLS 近似分数将答案小写、折叠空白，按最长字符串长度归一化编辑距离，相似度大于 0.5 才计分，取多个标准答案中最高分。主分数使用相同文本规范化后的精确匹配。区间为相对同档 confidence 的准确率差，乘 100 得百分点。

补充分析在 evaluate 后运行 python third4.py。doc4_third.json 保存开发门槛与逐档结果，t=2 表示禁用。doc4_third.csv 仅列有冲突且请求高清的样本。分析使用真值统计机会数量，运行时门槛不访问真值。
