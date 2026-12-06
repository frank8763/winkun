# T874 窄布局两个分歧任务的已有轨迹核验

固定旧碰撞项 dev_task6_21 与 sector5，分别读取 T873 的三条稀疏配置、T858 的两条全量扰动配置。T849 的 W′ 两条已核记录可以按单条文件和 SHA 访问，本次将其作为单列终局与轨迹参考。核验源、文件、行为哈希、同场景、积分、首观测、目标、时钟和终局。仅用共同决策起始步对齐，不把单侧尾段插值给另一策略。 [前置决定](../t873_narrow_coverage_frozen_panel/TRACE_FOLLOWUP.md) · [T858 全量结果](../t858_frozen_response_panel/FINDINGS.md)

每任务四个预定配对为稀疏中心对稀疏普通扰动、稀疏普通扰动对稀疏响应加权、全量普通扰动对稀疏普通扰动，以及全量响应加权对稀疏响应加权。报告观测和执行命令首个逐位差、位置与航向首差、平面首次达到 1 cm 分离的决策点、重叠段最大位置差、样本最快接近与终局。轨迹点仅保存已有决策采样及终态，供论文图使用。1 cm 是说明量级的描述阈值。两条 W′ 只作参考，不重跑。验收数据只作诊断和复现材料，不参与选择标签或改变模型。

## 一手依据

TaSIL §3 与图 1 把轨迹的最大偏差与控制误差分别定义，保证依赖专家闭环的增量稳定性。Simchowitz 等 COLT 反例给出训练误差与闭环误差脱钩的可能，DART 作者采集器保存真实动作以重建已执行轨迹。本次只在同一 Stage 车辆、传感器与时钟口径下做已执行轨迹诊断。无 Jacobian、模型或新干预。最早命令差是观察点，后续因果归因需另有干预数据。 [TaSIL §3](https://papers.neurips.cc/paper_files/paper/2022/file/7f10c3d66c3b7863a9cda255dcac5bb7-Paper-Conference.pdf#page=4) · [COLT 反例](https://proceedings.mlr.press/v291/simchowitz25a.html) · [DART 作者采集](https://github.com/BerkeleyAutomation/DART/blob/c6b2a860f393d274da20c0df8be06154b99070f8/experiments/tools/statistics.py#L95-L128)

主、冷各 35 秒，科学外层 250 秒，Release 及索引完整读回 120 秒，新原件 4 MiB，每文件 1 MiB。零原生、物理、模型、优化器。CPU14 单线程 CPU-only、含 SMT 连续隔离 30 秒、8 GiB 零 Swap、原盘限额。
