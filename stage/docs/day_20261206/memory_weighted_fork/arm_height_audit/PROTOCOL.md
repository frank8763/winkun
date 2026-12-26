# Stage 机械臂实际存档姿态和障碍高度

固定读取原端点、反向资格中八个训练根两分支共十六条完整原件，仅取各自保存的初始与终止积分。原始终局不重跑。锁源索引、场景、26 几何清单与已审车体初态。主审各做一次同一训练底表零步初始化，独占 worker。主算恢复积分到分离的 MuJoCo 数据对象并调用运动学，独审通过独立状态读取 API 与位置正向算子核同一输入。记录七轴的初末角度、速度、基座高度和姿态、18 项机械臂及附件的实际高度范围。所有 21 静态障碍核实体的上下表面、margin 和 gap。核实际调用的 step 代码标识、模型中关节限位、阻尼、弹性、传动和等式约束。存档采样点只提供活动范围的下界及对应姿态的高度。要缩小整回合包络，须另有持续的实际运动约束或独立三维保守界。 [训练端点](../endpoint_qualification/FINDINGS.md) · [反向资格](../reverse_qualification/FINDINGS.md) · [车体原占据界](../vehicle_articulated_bounds/FINDINGS.md)

按 MuJoCo 3.9 核状态存取、位置正向与软约束。配置限位、等式和接触是动力学求解条件，不能仅凭模型字段当作绝对运动边界。主审各 CPU14／15 单线程 CPU-only，同一 Stage 服务 8 GiB、零 Swap，整物理核含 SMT 连续隔离 30 秒。入场上限 120 秒，主审各 85 秒并行，外层 235 秒。每角色零步初始化一次，零物理、完整原生、策略前向、采样、优化器及验收。新增 2 MiB、单项 192 KiB，留 150 秒备份逐件读回。若身份或预算不符则保留实际结果和缺测。 [MuJoCo 状态 API](https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html) · [MuJoCo 3.9 接触和约束](https://mujoco.readthedocs.io/en/3.9.0/computation/index.html)
