# 北墙和南内带提前接管的文献核对

2026-12-09 核对 AISTATS 2011 DAgger 第 1–2 节、NeurIPS 2022 TaSIL 第 2–3、5 节及固定版本作者实现、MuJoCo 3.9.0 手册和状态枚举源码。

## 连续控制中的闭环反馈

- DAgger 论文指出，顺序决策中早期动作改变以后会遇到的观测。TaSIL 将这种反馈写成连续值、离散时间的闭环系统。其稳定性定义表明，具备增量输入到状态稳定性（δ-ISS）的参考闭环可限制有界动作扰动造成的轨迹偏差。单点动作差的大小无法单独判断终局。作者实现除动作误差外还可比较策略对状态的雅可比矩阵，论文在 Ant 等标准 MuJoCo 任务中评估训练方法。本次使用 Stage 原局部观测和已冻结的两端点控制，依据原生终局判断固定切换时点。 [DAgger 第 1–2 节](https://proceedings.mlr.press/v15/ross11a/ross11a.pdf#page=2) · [TaSIL 第 2–3 节](https://proceedings.neurips.cc/paper_files/paper/2022/file/7f10c3d66c3b7863a9cda255dcac5bb7-Paper-Conference.pdf#page=3) · [TaSIL 第 5 节](https://proceedings.neurips.cc/paper_files/paper/2022/file/7f10c3d66c3b7863a9cda255dcac5bb7-Paper-Conference.pdf#page=9) · [作者损失实现](https://github.com/unstable-zeros/TaSIL/blob/4b10cb71a220dac0cf961618b8d68580c4779722/imitation_learning/__init__.py#L55-L81)
- MuJoCo 3.9.0 将控制与传感器缓冲区 `mjSTATE_HISTORY`、热启动加速度、执行器激活及用户输入纳入 `mjSTATE_INTEGRATION`。手册将逐位复现限定在同版本、同架构和完整积分状态下，并指出接触积分可放大微小数值偏差。设置状态后，派生量要按原采样顺序更新。Stage 另需核对引擎外的循环状态、历史观测及已执行命令。协议以首持有的积分摘要和实际命令匹配作为切换前提。 [状态枚举](https://github.com/google-deepmind/mujoco/blob/3.9.0/include/mujoco/mjtype.h#L434-L456) · [缓冲区与延迟](https://mujoco.readthedocs.io/en/3.9.0/modeling.html#delays) · [派生量一致性](https://mujoco.readthedocs.io/en/3.9.0/computation/#consistency-in-mjdata) · [复现限制](https://mujoco.readthedocs.io/en/3.9.0/computation/#reproducibility) · [Stage 协议](PROTOCOL.md)

## 本次证据范围

上一轮在 1.600 秒（800 步、八持有）切换，北墙 T786→T501、南内带 T501→T786，两个续行均碰撞。本次保持各自的几何、重置和冻结端点，只将切换提前到 0.200 秒（100 步、一持有），之后由接管的冻结策略闭环控制至原生终局。时间是唯一预注册变量，提前切换引起的后续状态和命令变化都属于该干预的累计效应。安全到达支持该固定家族的时点效应，两臂若仍碰撞则保留这两个固定时点的负结果。证据范围为两个既有训练家族和两个固定时点，泛化需独立样本。八持有资格沿用原 0/2 结果。 [八持有协议](../north_south_same_prefix_qualification/PROTOCOL.md) · [八持有结果](../north_south_same_prefix_qualification/endpoints/FINDINGS.md) · [本次协议](PROTOCOL.md)
