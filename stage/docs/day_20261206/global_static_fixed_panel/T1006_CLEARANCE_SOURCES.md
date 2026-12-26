# T1006–T1007　以逐人净空为训练信号的证据与反例

2026-12-16 检索，先于新数据采集。问题来自 [T1005](T1005_SIGNAL_RESULTS.md) 的 191/192 前后净空变化方向相反，以及 56 对未换束反转仅 1 对两端都对。这一分布中“快慢”与过线先后联动，固定猜半差为正就可以覆盖全部反转。先问在少数换束之外是否存在更稳定的中间监督。

* [BADGR，v2](https://arxiv.org/abs/2002.05700) 及[作者仓库](https://github.com/gkahn13/badgr) 的说明和训练、规划入口分别说明动作条件结果预测与运行时规划。这里仅用已记录的一拍动作对构建训练期反事实，不采用其相机、候选动作搜索或控制器。
* [CrowdNav Prediction AttnGraph 作者实现](https://github.com/Shuijing725/CrowdNav_Prediction_AttnGraph/blob/main/crowd_sim/envs/crowd_sim_pred.py#L197-L209) 在时间和行人两个维度计算未来冲突。按人保留影响量有先例。这里对非全向车的原生车身逐步实测，监督量是分动作、分人的最小净空，不把行人坐标、未来预测或身份当作策略观测。
* [SICNav-Diffusion，2025](https://arxiv.org/abs/2503.08858) 的引言与联合评估讨论了开放环预测和闭环控制指标可能不一致，其交互规划与本项目固定横穿行人和单 Actor 不同。只能检验预测，不能以此证明实际避障改善。[T1004](T1004_RISK_READOUT_RESULTS.md) 也显示增大响应可能损伤同向病例。
* [DR-SPAAM 作者实现](https://github.com/RWTHVision/2D_lidar_person_detection/blob/master/dr_spaam/dr_spaam/model/dr_spaam.py#L209-L235) 区分局部和全景激光。本次使用 T1005 车载坐标对齐与圆弧假设，未连接后方盲区。几何特征只是诊断通路，若获支持仍须研究原始激光下的端到端表征。

只阅读上述论文的相关摘要、方法或讨论和仓库所列片段，没有借用代码、模型或训练数据，未核验每个外部训练预算。传感器、动作、物理时钟、终止和测试分布均不可直接横比。没有宣称逐人预测或岭回归本身具有首创性。
