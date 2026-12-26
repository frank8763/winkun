# 转向、纵移和分段动作的依据

检索于 2026-12-16。用于 T1028 的耦合核验、T1029 的同位移对照及随后的多拍验证。没有复制外部代码、使用外部模型、数据集或轨迹规划器。

- [MuJoCo 3.9.0 计算说明](https://mujoco.readthedocs.io/en/3.9.0/computation/)与[同版官方实现](https://github.com/google-deepmind/mujoco/blob/3.9.0/src/engine/engine_forward.c)。本地运行版本 3.9.0。查看了文档和源码入口。控制设定、执行器输出与接触下的实际运动各有独立量纲。对照同时核入轮速指令、轮转角、关节和车身运动，不把未记录的摩擦力当成已测量量。
- [CommonRoad 可行性核验 2025.4.0](https://cps.pages.gitlab.lrz.de/commonroad-drivability-checker/api_feasibility.html)与[基准论文](https://commonroad.in.tum.de/static/media/LA17.8f9d9dc3.pdf)。查阅接口和论文节选，采用在给定模型下核对实际轨迹的原则。该基准不提供本车的接触动力学或行人交会标签，不能以运动学自行车模型替代本车实测。
- [De Iaco 等 2020 年预印本](https://arxiv.org/abs/2001.11159)讨论转向避让需具备可用的相邻空间。[2024 年联合避碰研究](https://www.inderscience.com/info/e_inarticle.php?artid=139186)考虑纵向和横向干预，[2025 年扭矩分配研究](https://pure.tue.nl/ws/files/381194024/On_the_Benefits_of_Torque_Vectoring_for_Automated_Collision_Avoidance_at_the_Limits_of_Handling.pdf)描述转向时速度和侧偏同时变化。只查摘要和相关段落。道路空间、底盘、轮速控制与传感假设不同。把已有分段动作作为待证伪的实验对照，不采用其路径规划、预测控制或通用安全主张。
- 反例来自本地 [H 组](T1027_EARLY_RESULTS.md)。单拍增驱加转向把部分后碰转为前碰，36 个原后碰起点没有一个达到 50 mm。等纵向位移仍可能伴随角速度、后续控制或轮胎状态差异，无法只凭一个端点认定纯几何作用。需计入新前碰、丢失的安全到达以及两个方向，保持单一冻结控制器，沿用 270° 激光、120 维观测、0.2 秒决策、2 ms 物理、全程 50 mm 和原生终止。所有块的 Actor、优化器及导航训练更新均为 0。
