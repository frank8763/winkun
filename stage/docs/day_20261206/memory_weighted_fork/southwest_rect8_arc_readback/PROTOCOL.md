# 八号横矩形的实走轨迹与固定几何弧线

只读两条已审安全端点档案。固定静态合同的关键段 x 从 −2.23 到 −1.84 米，在 65 个固定横坐标用原生决策折线的首次向东穿越读出横向坐标和时间，分别报告实走北向增距、原名义圆弧增距、实走最大偏离以及两臂在同横坐标的最大距离。另报同决策时钟下平面最大距离，区分时序与空间。判别尺度 5 厘米复用既有独立诊断尺度，仅用于解释这两个成功回合。 [端点原件](../southwest_rect8_north_arc_endpoints/FINDINGS.md) · [静态几何](../southwest_rect8_north_arc/FINDINGS.md) · [尺度](../t792_rescue_path/PROTOCOL.md)

按已知 21 障碍逐决策复核全部原 48 射束的首返回。原测距与计算在 2 微米内才归因，保留缺测。每个决策取八号矩形最短右侧首返回，记录全段与关键段覆盖、实执行离墙转向、车头实际偏转及两冻结端点的同历史转向范围。以当前车头到矩形最近点的有符号夹角定义命令是否背离障碍。关键段未达到或某次回波无确认均单列。主算用 MuJoCo 原生几何射线和数组内插。冷审用解析射线与独立标量折线内插。

2026-12-07 核 LaValle 的车辆转弯几何、MuJoCo 射线接口、Simchowitz 等连续控制闭环反例摘要。几何圆弧作离线入场见证。已执行的转向与位姿用于解释证据。 [车辆几何](https://lavalle.pl/planning/bookbig.pdf#page=860) · [射线](https://github.com/google-deepmind/mujoco/blob/3.9.0/src/engine/engine_ray.c) · [闭环反例](https://proceedings.mlr.press/v291/simchowitz25a.html)

CPU14／15 各一单线程 CPU-only，含 SMT 物理核连续隔离 30 秒，准入 120 秒，角色各 75 秒，科学墙钟 225 秒。共用 8 GiB、零 Swap，新增 2 MiB、单件 192 KiB，读回 150 秒。零初始化、原生回合、物理步、前向、采样、优化器和验收。既有成功终局完整保留。
