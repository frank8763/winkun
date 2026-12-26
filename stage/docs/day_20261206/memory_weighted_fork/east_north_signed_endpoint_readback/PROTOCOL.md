# 东侧双到达与北墙异终局的有符号轨迹复核

锁东侧外带双到达与北墙西向到达／碰撞两根四份许可训练回合原件。复核归档成员、源与模型标识、积分、首包、命令、时钟和终局。北墙沿用已独审的障碍几何及零步身份。只读 554 份决策观测，按原 48 束、前 0.48 米和高 0.36 米的传感器原点、21 件实际形状复核首返回。从档案保留每个锁定障碍第一次 2.20 米内且有可验证归因的回波，记录束号和方位。误差超限的束单列。锁北墙为零号矩形，东侧为实际左箱和右柱。 [东侧端点](../east_outer_northbound_opposed_box_then_post_endpoints/FINDINGS.md) · [北墙端点](../endpoint_qualification/FINDINGS.md) · [既有北墙几何复核](../north_wall_exit_geometry_contrast/FINDINGS.md)

两根统一使用已保存的决策参考点及终点，按共同决策时钟报告最大位置差、沿起终点轴和左侧分量。再取起终点弦的 25%／50%／75% 三个固定法向截面，分别用已保存区间内的首次过面线性估计，缺过面即缺测，不推算区间外。报告 T786 减 T501 的过面延迟、左向偏移、离目标距离和到指定形状的有符号参考点距离。正障碍距离差表示 T786 参考点更远，几何参考点距离与全车净空分别使用。禁止根据原终局事后挑截面。既往北墙同时钟分离与等程分离不同，本次以同一空间截面检查方向，不能用单次比较断言反向家族成立。 [等程反例](../north_suffix_path_alignment_resource_recovery/FINDINGS.md) · [空间与时序分离](https://hcr.ijs.si/resources/papers/ras18.pdf#page=2) · [连续控制反馈反例](https://proceedings.mlr.press/v291/simchowitz25a.html) · [MuJoCo 射线定义](https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html#ray-collisions)

CPU14／15 各一不同完整物理核的逻辑线程，各单线程、CPU-only、独享目录。含 SMT 连续隔离 30 秒，准入 120 秒，两角色各限 85 秒，科学总限 240 秒，运行持续守卫。主算使用 MuJoCo 几何求交与向量化计算，冷审使用解析求交和标量计算。主冷原始结果须逐字节一致，保留全部证据。本块模拟器初始化、物理步、原生回合、模型前向、采样、训练、验收均限零。8 GiB 零 Swap、整块 2 MiB、单件 192 KiB，盘余大于 40 GiB，runs 9.95 GiB 内保留 128 MiB。原件和索引备份准入 40 秒、逐成员读回 150 秒。只对已关闭资料取证，任何失败按合同收尾。
