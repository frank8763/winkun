# 固定南向训练根的冻结双端点与机械臂实测

只在已通过静态和原生零步独审的北墙东侧固定训练根上运行原 T501、T786 各一次。场景、起点、目标、完整初始积分、首包、原生步长和 34,697 步任务上限须逐项等于上轮。两个候选的哈希沿用原完整端点比较。共同冻结 Actor 及执行出口沿用。两个完整回合各自保存真实命令和观测，独审逐条复算完整冻结 Actor 命令及共同前缀判据。分别报告到达、碰撞、超时、越界和缺测。同根异终局只供后续共同前缀选择。 [冻结端点方法](../endpoint_qualification/PROTOCOL.md) · [固定入场](../north_inner_southbound_zero_step/FINDINGS.md)

在初态和每个 2 毫秒原生调用后旁路记录时钟、全位置和七轴速度。量出实际关节范围、峰值速度、底盘高度和倾斜。两角色在分离数据对象中将每个保存位置转换为世界几何，分别用向量投影和逐几何公式核 18 项机械臂碰撞体最低高度。匹配存档初末积分和真实决策边界，检查所有每步样本数和时钟。纯几何重建以保存的实际姿态为准，碰撞与到达以原生标志为准。高度比较针对实测 0.50 米的障碍顶，报告离散原生样本，适用范围为这两条已记录路线的离散时刻。保持保守筛场包络。2026-12-07 核 MuJoCo 运动学 API、3.9.0 源码与求解说明。接触和几何投影的定义决定两者各自证据范围。 [原机械臂样本](../arm_height_runtime_recovery/FINDINGS.md) · [MuJoCo 运动学](https://mujoco.readthedocs.io/en/latest/APIreference/APIfunctions.html#mj-kinematics) · [3.9.0 源码](https://github.com/google-deepmind/mujoco/blob/3.9.0/src/engine/engine_core_smooth.c) · [接触求解](https://mujoco.readthedocs.io/en/3.9.0/computation/index.html#simulation-pipeline)

T501 和 T786 分别在 CPU14 和 CPU15 独立 worker 并行。同一服务块最多两回合、69,394 原生步，每角色一次原生初始化，零优化器、采样和开发／留出验收。每进程单线程 CPU-only，整物理核含 SMT 连续 30 秒隔离，持续核重叠。入场等待上限 120 秒，主算与独立重建共 370 秒并行，科学绝对截止 510 秒。服务合计 8 GiB、零 Swap、单件 8 MiB、增量 18 MiB、既有 Stage 盘限。原件与索引远端读回另限 150 秒，优先逐成员校验。身份、资源或时钟条件不符或达到预算即收尾并保留已完成与缺测，禁止恢复已开始的完整回合。
