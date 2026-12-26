# 东北固定转向的全场地净空复核

固定原根、场景及 73 个名义姿态，核 10 个矩形、11 个圆柱和场界各自的参考点与车体模板净空。目标入圆、目标中心净空、34 条训练折线排重、26 项早期验收角色判定复用已审原件。原资格失败按原口径保留。复核只改变几何下界算法，两个冻结分支继续等待完整端点资格。 [原合同](../northeast_cluster_turn_static/PROTOCOL.md) · [两限制项独审](../northeast_cluster_clearance_diagnostic/FINDINGS.md)

参考点对圆柱用有限直段和圆弧的连续最短距离，矩形及场界沿用最近采样点位移扣减。车体对矩形逐姿态取四个单位分离轴中最大的投影间距，扣原车体最大位移；与外接框下界均保留。圆柱与场界沿用旋转模板和原运动界。主算用支撑函数，冷审逐角投影，圆弧按原两个独立公式复核。所有判定用原阈值，参考点下界至少 0.30 米、车体下界严格为正。任一障碍或原角色门不足即关闭复核。全部通过只给出静态资格，须另立真实零步合同核原生车体及观测。

2026-12-07 核 Eberly 分离轴第 2–3 节及作者点至圆弧实现索引，并对照 Tang 等关于离散检测漏掉采样间碰撞的分析。使用 Stage 原场景参数与位移界，核验固定轨迹，无外部代码移植和部署导航变更。 [分离轴](https://www.geometrictools.com/Documentation/MethodOfSeparatingAxes.pdf) · [作者实现](https://www.geometrictools.com/Source/Distance2D.html) · [连续碰撞检测](https://gamma-web.iacs.umd.edu/papers/documents/articles/2009/tang09.pdf)

主算和冷审各 65 秒，各自最多等待隔离 120 秒，科学总限 420 秒，远端逐成员与索引读回 150 秒。CPU14 单线程 CPU-only，含 SMT 整核连续隔离 30 秒，8 GiB 零 Swap。新增运行盘 1 MiB、单件 192 KiB，沿用 Stage 全局盘限。零初始化、原生回合、物理、前向、采样、优化器和验收。
