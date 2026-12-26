# 中央开口一次清空状态后的行程与时钟对齐

只读原 T786 完整碰撞档和一次第 43 决策清空后的完整终局档。固定 4,300 步共同锚点，逐一核执行前缀、实际持有摘要、场景、目标和两条终局。将之后的真实决策位姿与最终位姿组成折线。以决策采样的累计平面行程为轴，在两条折线共有的绝对行程上取 101 个等距点，含首尾。线性插值对比平面分离和到达同一行程的时间差。另在共有原生时钟范围取 101 个等时点，核与按行程对齐的平面分离有何差异。报告两条终态位姿距离、最早恢复满驱动的实际决策与原生时刻。沿用既有 0.05 米作为描述尺度。 [原终局](../center_gap_endpoint/FINDINGS.md) · [介入终局](../center_gap_front_carry_terminal/FINDINGS.md) · [早期 5 厘米尺度](../endpoint_qualification/FINDINGS.md)

主算 NumPy 折线累计及插值，独审用逐段标量累计与线性插值。以两个既有完整终局为准，终态位姿间距不作碰撞体身份判定。两轨迹均有同一事件时，只比共同支持区间，缺少满驱动事件时留缺。无新原生、物理、前向、采样或优化器。主审各 80 秒，初等 120 秒，外层 470 秒，备份读回 130 秒，新增 1 MiB、每件 128 KiB。CPU14 单线程 CPU-only、含 SMT 物理核持续隔离 30 秒、8 GiB 零 Swap 和现有盘限。

2026-12-07 核 KITTI 里程计沿路程分段评价及 Eiter、Mannila 作者稿对不同遍历速度的处理。这里使用固定累计平面行程的简单对齐、不优化对应关系，按时钟结果同时保留。仅使用自身观测位置，NumPy 的线性插值由独立标量实现复核。 [KITTI 官方基准](https://www.cvlibs.net/datasets/kitti/eval_odometry.php) · [轨迹距离作者稿](https://www.kr.tuwien.ac.at/staff/eiter/et-archive/files/cdtr9464.pdf) · [NumPy 插值实现接口](https://numpy.org/doc/stable/reference/generated/numpy.interp.html)
