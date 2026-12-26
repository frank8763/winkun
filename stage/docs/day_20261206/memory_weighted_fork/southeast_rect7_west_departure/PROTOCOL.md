# 东南七号矩形西面内侧的固定训练来源

在窄布局固定 (2.45, −3.37) 到 (2.15, −4.75)，初始朝向取起终点连线。相对于七号矩形名义西面 x=3.70，从其内侧向南并逐步向西离开。关键段 y 为 −3.47 至 −4.15 米，处在该矩形侧面投影范围。这个机制与沿东侧外缘下行的既有训练根可按真实折线区分。它使用竖矩形内侧而非北墙绕端、西北四号矩形或西南圆柱的来源。固定一个训练候选，不读取两冻结分支的新输出。 [窄布局底表](../training_geometry_inventory/FINDINGS.md) · [已有东侧端点](../endpoint_qualification/FINDINGS.md) · [原四号矩形关闭结论](../northwest_rect4_north_face_departure_audit_recovery/FINDINGS.md)

采用任意关节角全车平面界。将四角按固定车头旋转得到外包框，每个等距名义采样点计算平移外包框到所有 21 个障碍及场界的距离，扣半采样步长和 1 厘米余量。全部仍须正净空。参考点沿线同样扣半采样步长并要求至少 0.30 米，目标中心净空至少 0.50 米。关键段向西离该西面至少 5 厘米。五个固定检查点中至少一处名义左侧 ±45° 外的原传感器首返回由该矩形形成，并位于 0.80–1.80 米范围。主算用 MuJoCo 原生几何射线，独审用解析求交。静态平移只作入场见证。 [原保守包络](../vehicle_articulated_bounds/FINDINGS.md) · [两条实测包络适用范围](../southbound_height_filtered_footprint_entry_recovery/FINDINGS.md)

复用上一固定名单中的 36 条许可训练折线。关键段到每条折线的连续间距下界须至少 0.65 米，起终点分别与已登记训练候选至少相距 0.65 米。对 26 项早期验收只核角色元数据和冲突，不作为训练轨迹。任一门失败则关闭固定根。通过只可另登记实际场景、重置和首包的零步资格。 [排重口径](../northwest_rect4_north_face_departure/PROTOCOL.md) · [反向资格门](../reverse_qualification/NEXT.md)

2026-12-07 核 LaValle §5.3.4 的距离采样与连续路径、MuJoCo 3.9 射线接口和 Simchowitz 等连续控制反例摘要。采用固定场地距离和形状公式，不引入导航算法，也不把静态准入作为闭环终局。 [距离界](https://lavalle.pl/planning/bookbig.pdf#page=230) · [原生射线](https://github.com/google-deepmind/mujoco/blob/3.9.0/src/engine/engine_ray.c) · [闭环反例](https://proceedings.mlr.press/v291/simchowitz25a.html)

CPU14／15 各一单线程 CPU-only，含 SMT 物理核连续隔离 30 秒。准入等待至多 120 秒，主冷各至多 80 秒，科学墙钟 230 秒，远端逐件与索引读回 150 秒。8 GiB 零 Swap，新输出 2 MiB、单件 192 KiB，沿用磁盘限额。零初始化、原生回合、物理、前向、采样、优化器和验收。
