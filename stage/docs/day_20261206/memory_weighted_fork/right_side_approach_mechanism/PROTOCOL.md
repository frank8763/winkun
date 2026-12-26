# 初始名义几何通过后的右向失败诊断

两冻结端点在同一静态准入根均碰撞。固定只读这两条完整、已审、已读回的原件。禁止重跑原根。比较从静止出发的前八个真实决策，报告两轴命令均值、转向范围、实际航向变化、位移及目标方向 ±15° 最小 LiDAR。两端依次使用同一实际回合时钟，不对齐虚构状态。 [原生证据](../right_side_approach_endpoint/FINDINGS.md) · [原准入](../right_side_approach_identity_recovery/FINDINGS.md)

记录首入 1.30 米，首入 0.65 米和最初接近中最近的决策。最初接近从起步算至首入 1.30 米后首次离开该距离带，未入带则只报告最近决策，范围按档案完整终止。比较由同侧最大中心转角、0.30 米目标参考点和 0.20 米成功半径构成的名义恒曲率圆。首次满足目标在车体前方、侧向偏移小于最小后轴半径且目标盘在该圆内部的时点，记录到第一次驶离前的有界区间内。主算用车体坐标，独审用世界圆心距离交叉核验。该筛查的解释范围限于这两条记录及名义恒曲率。 [原同类筛查](../terminal_geometry/FINDINGS.md)

2026-12-07 查 Kong 等对运动学与实际车辆预测误差的实测比较，以及 MuJoCo 官方前向运动学说明。采用 Stage 自身已审轴距和转向界，将名义静态几何与实际访问状态并列。新块无物理、引导、教师、模型前向或优化器。主审各 75 秒、初等 120 秒、科学外层 450 秒、读回 120 秒、新原件 1 MiB、单件 128 KiB。CPU14 单线程 CPU-only、整核含 SMT 连续隔离 30 秒、8 GiB 零 Swap、既有盘限。 [车辆模型比较](https://nuhuo08.github.io/control/IV_KinematicMPC_jason.pdf) · [MuJoCo API](https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html#mj-forward)
