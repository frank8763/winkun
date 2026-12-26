# 同一北墙的西向绕端和南向沿侧对照

锁定北墙西向原 T501 到达、T786 碰撞，以及北墙东侧南向两原碰撞，共四条已独审训练原件。场景、两分支、起终点、完整初态与执行命令按原哈希。比较同一障碍的参考点跨墙轴事件、穿越处与北端的纵向间距、起终点是否居于墙轴两侧。对每个存档决策用同一 21 障碍底表找原 48 束首返回，仅在原值与计算在 2 微米内时归因。记录北墙最短首返回及 0.50 米内时命中北端或侧面、目标和最近墙点相对方位、真实转向及同历史两端能否背离最近墙点。回波缺失与未进入近带均保留。正转向相对车头为左。方向以当前车头到墙点的夹角取符号，不代替真实转弯效果。参考点跨轴用相邻决策折线求交。 [原异终局](../endpoint_qualification/FINDINGS.md) · [原双碰撞](../north_inner_southbound_endpoints/FINDINGS.md) · [西向跨轴既有核验](../northwest_lineage_screen_recovery/FINDINGS.md)

这项固定比较检验已有绕端到达能否提供沿同侧及时脱离所需的几何和实执行来源。覆盖与未覆盖均为档案证据，禁止据此重跑这些根或追加邻近变体。2026-12-07 核 MuJoCo 3.9 原生射线与解析独立接口，核路径类研究的固定障碍和起终点定义，以及连续控制中小动作差不能推出闭环近似。场地几何仅用于离线诊断。 [引擎作者实现](https://github.com/google-deepmind/mujoco/blob/3.9.0/src/engine/engine_ray.c) · [接口](https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html#mju-raygeom) · [路径类别原文](https://publications.ri.cmu.edu/topological-constraints-in-search-based-robot-path-planning) · [连续控制反例](https://proceedings.mlr.press/v291/simchowitz25a.html)

CPU14／15 单线程 CPU-only，两个独立计算过程含 SMT 物理核隔离连续 30 秒，等待上限 120 秒，角色上限 85 秒，总科学 230 秒。共用 Stage 服务内存 8 GiB、零 Swap，新增 2 MiB、单件 256 KiB、备份逐成员读回 150 秒。零初始化、原生回合、物理、前向、优化器、采样及验收。
