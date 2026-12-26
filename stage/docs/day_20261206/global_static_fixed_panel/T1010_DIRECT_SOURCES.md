# 2026-12-16　直接风险回归与横距反例

[既有独审](STAGE_COLD_REVIEW_20261216.md)指出一次诊断中的直接岭只能表达全局二次关系。取逐人、逐动作最小值并截断产生分段关系，直接岭吃亏可能源于函数类限制。[B 组](T1009_TRANSFER_RESULTS.md)的远近规则覆盖全部 29 对反转，却无法同时命中同向两端。

- [Lakshminarayanan 等，NeurIPS 2017，摘要](https://proceedings.neurips.cc/paper/2017/hash/9ef2ed4b7fd2c810847ffa5fa85bce38-Abstract.html)给出可并行的深度集成。此处只取多初值等权的点估计，不估计预测分布或校准。[Kingma 与 Ba，Adam 摘要](https://arxiv.org/abs/1412.6980)与[PyTorch 官方实现](https://github.com/pytorch/pytorch/blob/main/torch/optim/adam.py)是优化参考。使用本机包，记实际版本与实现摘要。不复制外部源码。
- [Grinsztajn 等，2022，摘要](https://arxiv.org/abs/2207.08815)与[作者基准目录](https://github.com/LeoGrin/tabular-benchmark)提示表格数据上深网未必优于树。这里样本少得多，且以布局为簇。新对照的强度要实测，不能宣称最佳直接算法。不扫描模型或利用旧测试选轮数。
- [Karamouzas 等，2014，摘要](https://arxiv.org/abs/1412.1082)以相对运动解释行人交互。与[先前阅读及代码记录](T1008_TIMING_SOURCES.md)合看，轴线时刻不能等同于接触时间。新四格设计在同一布局使纯真值横距函数在等距变速边给相同答案，纯真值速度函数在等速变距边给相同答案。另查远而先过的反例。估计误差、车况与横距历史仍然可用，不能推论内部机制。
- [DRIP 原文](https://arxiv.org/html/2610.40050v1)等近邻见[投稿稿件](submission_20261216/Manuscript_Anonymous.pdf)。上述基准不共享本地 270° 激光、六帧 1 秒历史、驱动单拍 0.2 秒、2 ms 物理步、冻结策略反馈、样本量和安全到达定义，不能横比数值。仅核所列页面和已有记录，未核远端代码版本。无导入地图、教师或规划器。
