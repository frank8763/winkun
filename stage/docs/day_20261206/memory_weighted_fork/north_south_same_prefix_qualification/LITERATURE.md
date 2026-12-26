# 南北训练家族同前缀资格的文献核对

2026-12-09 核对 MuJoCo 3.9.0 固定版本手册与源码、CoRL 2018 CAPs 正式论文第 3–4 节和附录 A、作者 CARLA 配置，以及 ICML 2019 反事实评估论文第 2–3 节。

## 原生状态与逐位重放

- MuJoCo 3.9.0 的 `mjSTATE_INTEGRATION` 由 `mjSTATE_FULLPHYSICS`、`mjSTATE_USER` 和 `mjSTATE_WARMSTART` 组成。它覆盖时钟、位置、速度、执行器激活和控制／传感历史、插件状态、控制与外力、等式约束开关、动捕位姿、用户数据及 `qacc_warmstart`。可用同一模型的 `mj_stateSize`、`mj_getState`、`mj_setState` 保存与恢复，也可用 `mj_copyState` 直接复制该位掩码指定的数据。逐位重放应保留热启动加速度。手册将精确复现限定在同一版本和架构，接触过程可放大微小数值偏差。若原配置启用睡眠并存在睡眠岛，手册要求复制整个 `mjData` 才能完整恢复其缓存状态。 [模拟手册](https://mujoco.readthedocs.io/en/3.9.0/programming/simulation.html#state-manipulation) · [枚举源码](https://github.com/google-deepmind/mujoco/blob/3.9.0/include/mujoco/mjtype.h#L434-L456) · [状态读写源码](https://github.com/google-deepmind/mujoco/blob/3.9.0/src/engine/engine_support.c#L148-L325) · [复现限制](https://mujoco.readthedocs.io/en/3.9.0/computation/#reproducibility) · [睡眠说明](https://mujoco.readthedocs.io/en/3.9.0/programming/simulation.html#sleeping)
- 状态写入后，接触、笛卡尔位姿和传感器等派生量需在与原轨迹相同的采样位置重建。 `mj_forward` 不推进时钟，但会执行前向计算并可调用已安装的控制回调。Stage 同前缀核验由此需对齐原生调用顺序、逐持有观测和实际执行命令，并在干预前核对完整积分向量及 MuJoCo 外部的循环状态、历史和计数器。相同命令的重放控制用于检验恢复本身。 [派生量一致性](https://mujoco.readthedocs.io/en/3.9.0/computation/#consistency-in-mjdata) · [前向调用源码](https://github.com/google-deepmind/mujoco/blob/3.9.0/src/engine/engine_forward.c#L1863-L1925) · [Stage 原协议](../PROTOCOL.md)

## 动作条件预测与证据范围

- Kahn 等的 CAPs 以当下观测和拟执行的动作序列预测未来事件，论文通过交叉熵法和滚动 MPC 选择动作。作者 CARLA 配置的测试预测窗为 12 次决策。论文附录的决策间隔为 0.25 秒，输入含相机图像，真实室内试验在采集场地中评估。Stage 的对应合同为 48 束局部观测、每 100 个原生步保持一条命令，共 0.2 秒。这里借用动作条件事件预测的定义，Stage 冻结策略直接产生控制，局部动作效应由原生配对重放验证。 [CAPs 论文](https://proceedings.mlr.press/v87/kahn18a/kahn18a.pdf) · [作者配置](https://github.com/gkahn13/CAPs/blob/master/configs/caps/carla/coll_speed_learnedroad_heading/offline/caps.py#L470-L491) · [Stage 零步合同](../south_inner_terminal_wall_zero_step/PROTOCOL.md) · [Stage 端点合同](../south_inner_terminal_wall_endpoints/PROTOCOL.md)
- Oberst 与 Sontag 给出随机转移下的反例。相同转移分布可以对应不同的个案反事实，须明确干预如何共享外源变量。对 Stage 的直接推论是，先验证两个分支来自同一实际历史及干预前快照，再在固定干预窗控制实际命令并锁定后续策略和扰动条件。所得结论限于该家族、该快照、该窗口和该续行规则。 [ICML 论文第 2–3 节](https://arxiv.org/html/1905.05824#S3)
- 北侧绕墙为 T501 到达、T786 碰撞，南内带为 T501 碰撞、T786 到达。两对的首个实际命令差都在决策 0。这支持两个独立整回合异终局家族，同前缀配对仍为 0。T792 有固定噪声下的一次持有替换先例，原碰撞档的独立分叉积分向量缺测。上述端点和先例都只能作为本次资格的依据，当前配对须以锁定窗口的实测干预和独立核对计数。 [北墙原件](../endpoint_qualification/FINDINGS.md) · [南内带原件](../south_inner_terminal_wall_endpoints/FINDINGS.md) · [研究状态](../../../RESEARCH_STATUS.md) · [T792 复核](../t792_single_hold_prefix/FINDINGS.md)
