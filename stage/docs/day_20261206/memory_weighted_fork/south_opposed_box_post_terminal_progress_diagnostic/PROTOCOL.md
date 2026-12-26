# 南侧纵箱柱双超时的原档末段进度诊断

固定 2 份南侧纵箱柱完整未到达档和 4 份北侧薄墙、东南同侧箱柱安全到达档。六档都按已锁 ROOT、实际 120 维首包、时钟、原生命令与终局哈希复核，合计 113,807 历史物理步。固定事件为首入目标 1.30／0.65 米、第一次目标到车头后方、最小目标距离、相对运行最近点退离 0.15 米、首次重新接近 0.15 米及终点。另记近带之后第一个完整一秒净接近不再为正的时刻。每个事件报车头到目标角、从过去 100 物理步的位移得出的行进方向到目标角、距离变化及当时原实际保持命令。小位移无方向时明确缺项。依据实际钟，不补插传感器或反事实控制。

只对两条南侧超时档，按原 48 束全场首交和真实前置原点重建两个移位物体的在档回波。保留不可归因束数量、首段四个连续包均未读到两形状的时刻、近带包是否仍可见，以及每物体末次前段命中。先后关系可比较失见早于还是晚于末段偏离，不能把命令、滑动进度或回波变化直接归因为因果。档案本身不产生新目标、训练标签或运行时路点。将两次完整超时只按事实与目标距离加入排重，62 条中仍 7 越界仅排除。 [南侧双超时](../south_inner_eastbound_opposed_long_box_post_endpoints/FINDINGS.md) · [四成功档](../successful_terminal_capture_preparation/FINDINGS.md)

2026-12-08 核 Coulter 的车体目标坐标与转弯失配反例、MuJoCo 射线实现及实际物理时钟文档、Simchowitz 等连续控制反馈反例。这里只用观测、实际命令和保守事件先后作离线诊断，不引入路径跟踪、外部规划器或任何教师。 [车体目标坐标](https://publications.ri.cmu.edu/storage/publications/pub_files/pub3/coulter_r_craig_1992_1/coulter_r_craig_1992_1.pdf) · [模拟积分文档](https://github.com/google-deepmind/mujoco/blob/main/doc/computation/index.rst) · [射线实现](https://github.com/google-deepmind/mujoco/blob/main/src/engine/engine_ray.c) · [闭环反例](https://proceedings.mlr.press/v291/simchowitz25a.html)

CPU 14／15 各绑不同完整物理核一逻辑线程及独享目录、单线程、CPU-only。含 SMT 连续隔离 30 秒准入，重叠只暂停本 Stage 角色。准入 120 秒、每角色 85 秒、科学总限 240 秒。块合计 8 GiB 零 Swap、空闲盘 >40 GiB、runs 9.95 GiB 加 128 MiB，新增及归档 2 MiB 上限、单件 192 KiB。主冷逐字节对照。零新增初始化、闭环、物理步、前向、采样、学习和验收。备份准入 40 秒、原件逐件及索引读回 150 秒。预算或身份不符则保留结果与失败，禁止重跑原回合。
