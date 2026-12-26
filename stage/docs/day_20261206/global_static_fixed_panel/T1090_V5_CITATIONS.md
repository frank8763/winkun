# v5 引用逐条核对与贡献范围

2026 年 12 月 18 日。适用版本为 [v5 主稿](submission_T1090_v5/Manuscript_Anonymous.pdf) 和 [v5 匿名包](Stage_RAS_Review_T1090_v5.zip)。本页供作者与审稿准备使用，未并入封存稿。

**9 条引文均有对应来源。** 第 2 页引用 1–8，第 16 页引用 9。第 17 页的 9 条书目和 9 个链接在 PDF、Word 与书目源中逐条一致。对照 6 条 Crossref 出版记录、2 条 PMLR 会议记录及 1 条 arXiv 版本记录，题目、作者姓氏顺序、年份、适用的卷页或文章号与稿件相符。MonoMPC 的 DOI 含 2025，卷期为 2026 年 2 月，稿件按卷期标年正确。DRIP 按 v1 预印本引用。

本次核对聚焦文中实际引用的论断。部分 IEEE 页面有访问验证，书目采用出版方登记的元数据，技术内容核对作者公开稿。未逐字比较作者稿和出版社最终排版，也未把链接匹配当作全文可访问保证。

## 每条文献能支持什么

|编号和位置|核对的原文位置|写作边界|
|---|---|---|
|1，第 2 节|[BADGR，图 5 和导航规划部分](https://arxiv.org/pdf/2002.05700#page=4)|根据候选动作序列预测事件并用于规划的先例。本文只离线比较两种输入，未复现其导航性能。|
|2，第 2 节|[Liu 等，图 2、式 1 和训练段](https://arxiv.org/pdf/2203.01821#page=3)|轨迹模块预测人的未来位置，图注意力策略利用这些信息建模交互。应明确两个模块各自功能，避免读者以为图策略直接承担轨迹预测。|
|3，第 2 节|[PairwiseNet，PMLR 229 摘要与书目](https://proceedings.mlr.press/v229/kim23d.html)|由几何形状对的距离估计整体碰撞距离。这里讨论跨动作一致的行人角色及其未来最小净空，不能把距离分解本身作为首创。|
|4，第 2 节|[MonoMPC，摘要及第 IV-A 节](https://arxiv.org/html/2508.07387v1) · [出版记录](https://api.crossref.org/works/10.1109/LRA.2025.3641112)|以单目图像提供场景信息，按控制序列估计最小净空分布。传感器、目标、控制方式不同，不能作同条件性能比较。|
|5，第 2 节|[DRIP v1 版本记录](https://arxiv.org/abs/2610.40050v1) · [第 IV-C 节，式 19–22](https://arxiv.org/html/2610.40050v1)|轨迹条件净空分布、风险分类和排序已有先例。式 22 的成对损失监督占据解码器的危险程度，不能写成直接优化本文的两动作风险差。|
|6，第 2 节|[Karamouzas 等，期刊摘要](https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.113.238701) · [作者稿图 1](https://arxiv.org/pdf/1412.1082v1#page=2)|行人间相互作用与外推碰撞时间相关。本文测到达初始车辆纵轴的时间，两者物理含义不同。|
|7，第 2 节|[TRPO，图 1 和 vine 采样](https://proceedings.mlr.press/v37/schulman15.pdf#page=5) · [PMLR 37 书目](https://proceedings.mlr.press/v37/schulman15.html)|从共同状态采不同动作和后续轨迹有先例。本研究用分支构建监督标签，没有据此更新策略。|
|8，第 3 节|[MuJoCo，作者公开稿摘要](https://roboti.us/lab/papers/TodorovIROS12.pdf#page=1)|支持物理引擎来源。本文的 2 ms 采样、目标半径、净空阈值及碰撞记分仍由本研究资料负责。|
|9，第 7.3 节|[SICNav-Diffusion，图 7 后的讨论](https://arxiv.org/pdf/2503.08858#page=7)|在其导航实验中，闭环表现最好的方法并非在各场景中都拥有最小预测误差。作者据此提示开环指标与闭环表现可能不一致。引用该观察不代表本文已验证闭环。|

## 下次合并稿时可直接替换的英文表述

现有结论有出处，无需仅因书目核查重新封装。下列改写用于明确方法分工、与最近工作的差异及结论强度。编号沿用 v5。

**第 2 节第一段，文献 2 附近**

Liu et al. use a trajectory predictor to estimate where pedestrians will move and an attention-based graph policy to model interactions among pedestrians and the robot [2].

**第 2 节第二、三段，文献 3–5 附近**

PairwiseNet estimates distances between geometric shapes to compute collision distance in articulated systems [3]. MonoMPC uses monocular context to predict a distribution of minimum clearance for a control sequence [4]. The DRIP preprint estimates trajectory-conditioned clearance from lidar occupancy histories and trains its occupancy decoder to rank candidate paths by hazard [5].

We ask whether the correspondence between clearance labels across commands matters. With the same observations and quadratic regression budget, we index the two targets for each command either by pedestrian role or by clearance rank. We then test whether a change in the predicted ordering identifies the sole qualifying intervention at both ends of a pair. The controller resumes after the intervention and receives no predictions.

**第 7.3 节第二句，文献 9 附近**

Samavi et al. found that the method with the best closed-loop navigation performance did not consistently achieve the lowest trajectory prediction errors across scenarios [9].

## 使用方法和限制

[书目与链接核查结果](../../../runs/t817_direction_control/t1091_v5_citations/REFERENCE_CHECK.json) · [离线核对程序](../../../experiments/t817_direction_control/t1091_v5_reference_check.py) · [本地读回](../../../runs/t817_direction_control/t1091_v5_citations/LOCAL_READBACK.json) · [v5 主结果与边界](T1090_V5_README.md)

程序默认只读本地快照。Crossref 的六项快照保存核对字段和收到的原始响应散列，未保留完整响应。PMLR 与 arXiv 的三项元数据按上表对应页面人工转录。程序可复核书目一致性，不能代替对原文含义的判断。没有将文稿、数据或作者资料交给外部检索服务。未改封存 v5，未做训练、仿真、外部验收或投稿。项目远端未核。
