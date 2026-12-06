# T873 窄布局覆盖与响应权重的闭环配对

只验收 T872 三臂最后一次通过有限步门的固定位移，从同一保存 W′ 重建适配器并落盘重载核哈希。三臂依次为中心普通回放、扰动普通回放、扰动响应加权。分别与同一 W′ 的 T849 已审旧碰撞、另一旧安全、两新安全作比较。复用控制终局，原 T858 候选不重复。按原四任务顺序逐项运行三臂，每任务保持相同实际场景、首观测、积分、目标、时钟以及从零 carry 的确定性自主执行。只用训练时已冻结的参数。 [T872 训练侧门](../t872_narrow_coverage_finite_comparison/FINDINGS.md) · [T849 已审核对照](../t849_t792_saved_recovery_provenance/FINDINGS.md) · [T858 原面板](../t858_frozen_response_panel/FINDINGS.md)

普通扰动相对普通中心检验训练覆盖，两个扰动臂相对比较响应权重。中心第二行比扰动对晚 0.2 秒，这是固定输入设计的一部分。每一比较单独判定能否额外救回已知碰撞旧项，同时保持原另一旧项和两新、无新增碰撞。报告每臂全部到达、接触、超时、越界和缺测。终局均恢复时如实记没有额外成功。任一固定终局缺测，则联合主判据缺测。评估记录只用于终局和独审，不参与候选拟合和参数改动。 [样本输入](../t871_narrow_coverage_ablation_inputs/FINDINGS.md)

## 2026-12-06 一手核对

TaSIL §3 的专家增量稳定条件连接了局部匹配和闭环状态偏差。Zhang 等 v5 附录 D 给出仅拟合扰动数据的偏差反例。DART 作者运行时分别记录意图和实际动作。Stage 的输入是两家族的原生因果历史，当前部署仅单网络、无外部专家、使用原限幅和接触终止；固定原生闭环是判定依据，离线命令门和训练损失单独报告。 [TaSIL §3](https://papers.neurips.cc/paper_files/paper/2022/file/7f10c3d66c3b7863a9cda255dcac5bb7-Paper-Conference.pdf#page=4) · [反例](https://arxiv.org/html/2507.09061v5#A4) · [作者采集](https://github.com/BerkeleyAutomation/DART/blob/c6b2a860f393d274da20c0df8be06154b99070f8/experiments/tools/statistics.py#L95-L128)

至多 12 原生、348,186 物理步、18 调用含四项零步检查及工作器启闭。单记录槽 576 KiB、文件上限 768 KiB、全新原件 12 MiB。主算 360 秒含末 35 秒核账、冷审 110 秒零新增物理，科学外层 680 秒，完整远端备份及索引读回 150 秒。零优化器，CPU14 单线程 CPU-only、含 SMT 连续资源隔离 30 秒、8 GiB 零 Swap、保留原磁盘限额。
