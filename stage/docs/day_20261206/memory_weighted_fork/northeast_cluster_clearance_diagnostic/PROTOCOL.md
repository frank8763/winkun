# 固定东北转向的两处净空界限复核

沿用上步已审根和唯一几何见证，固定原 8 段直行、64 段左转及其 73 个姿态。本项只核五号柱和矩形 5 两个限制项。主、冷审各自从远端已核索引验证该角色的原结果、根和锁定几何。保留原静态门失败及候选关闭，不新增重置、终局或训练来源。 [原合同](../northeast_cluster_turn_static/PROTOCOL.md) · [原结论](../northeast_cluster_turn_static/FINDINGS.md)

五号柱以圆心至参考点直段和限制圆弧的连续最短距离减柱半径。主算用向量投影与有向夹角，冷审用固定北向直段及极角范围。矩形 5 在原各采样姿态计算四个单位分离轴的间距，取各自最大的轴间距，再取全段最小并扣与原合同相同的运动界限。主算用两矩形在轴上的支撑值，冷审分别投影四角。只有某采样姿态各轴都重叠才报告模板在该姿态重合。净空下界不能排除接触时记录证书不足。其它障碍、真实车体动力学和导航终局不进入本诊断。 [分离轴原文](https://www.geometrictools.com/Documentation/MethodOfSeparatingAxes.pdf) · [作者点至圆弧实现索引](https://www.geometrictools.com/Source/Distance2D.html) · [原保守推进参考](https://gamma-web.iacs.umd.edu/papers/documents/articles/2009/tang09.pdf)

2026-12-07 核对投影法及连续运动的位移界限，沿用本地几何记录和模板，未移植外部实现。主算、冷审各 65 秒，入场各最多等待 120 秒，科学总限 420 秒，备份读回限 150 秒。CPU14 单线程 CPU-only、SMT 整核隔离至少 30 秒、8 GiB 零 Swap。新增盘最多 1 MiB、单件 192 KiB、原全局盘限。零初始化、原生、物理、前向、采样、优化器及验收。
