# 东界外双柱碰撞的实测轨迹与冻结状态归因

仅使用已审并远端读回的东界外双柱 T501、T786 两份原闭环。锁 32,617 个完整原生物理行、328 个已执行决策、两份终态积分、双柱零步身份及 21 项静态几何。用每步参考点相对注册直线的有符号横偏，核首次越过原固定直线最小条件净空数值、最大横偏与终态。该交叉仅比较数值尺度，实际走线和航向不同。每个决策从 90° 左右扇区、2 米内的候选束复算近侧回波。分别记录两个连续包的左柱首见、右柱首见，以及右柱首次在两个连续包里成为两柱中最近的已归因回波。无实测支持时记缺测或从未出现。记录附近实执行、同历史两个冻结端点差、实测位姿和步数。使用原生几何射线与冷审独立解析交点。 [固定布局](../east_extension_alternating_cylinders/ROOT.json) · [终局](../east_extension_alternating_cylinders_endpoints/FINDINGS.md)

主冷各一次恢复此根已知零步场景，零策略前向。逐臂把原存完整终态积分载入独立 scratch，保持原时钟，分别用 MuJoCo 前向或位置阶段计算接触，全程禁止所有时间步进。保存非地面车体接触对、几何名称、距离和两柱最近窄相距离，由原碰撞口径 0.002 米判断。原生步未保存接触对，scratch 列表仅作终态几何归因。无法归因时保留原碰撞，不将最近体当作原生接触。原先一帧的完整关节状态未留，逐步账只读已存位姿与旗标。 [原生零步](../east_extension_alternating_cylinders_zero_step/FINDINGS.md) · [MuJoCo 3.9.0 接触](https://mujoco.readthedocs.io/en/3.9.0/computation/index.html) · [几何距离接口](https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html#mj-geomdistance)

2026-12-07 核阅 MuJoCo 3.9.0 接触计算与 API，另查看 Todorov 等 IROS 2012 原文中接触检测和求解的分工。本块只重算已保存终态的几何条件，保持原终局和控制合同。两臂固定保存，归因不明也不重跑。 [引擎原文](https://homes.cs.washington.edu/~todorov/papers/TodorovIROS12.pdf)

CPU14／15 两独立物理核、各单线程 CPU-only、含 SMT 连续隔离 30 秒，块合计 8 GiB 零 Swap，准入 120 秒、主冷各 100 秒、总科学墙钟 260 秒、备份 150 秒。新增运行盘 2 MiB，单件 192 KiB。主冷各一次参考零步与两次完整终态 scratch，最多六份定稿科学记录及日志。零新增完整回合、物理步、前向、采样、更新或验收。
