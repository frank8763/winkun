# Stage 静态导航、困难前缀与碰撞约束的已有研究

**截至 2026-12-12。** 最接近 Stage 安全小试的公开对照是 MetaUrban 的静态 PointNav。它已经比较同一轮式平台上的普通 PPO 和 PPO-Lagrangian。困难前缀学习另有 RARE 等状态恢复先例。两类文献合起来，把 Stage 的研究问题收窄到了具体的训练效果：从本策略能够到达的困难前缀采集新后缀，能否提高正常重置时的安全到达率；在相同训练条件下，另加碰撞约束又能带来多少改变。[MetaUrban 表 1 与附录 D.1](https://arxiv.org/html/2407.08725v2) · [RARE 原文](https://icaps24.icaps-conference.org/program/workshops/rddps-papers/Gros-RDDPS24.pdf) · [Stage 续行草案](../END_TO_END_RL_PREFIX_CONTINUATION_DRAFT.md)

| 一手研究 | 与 Stage 可核对的部分 | 决定结论适用范围的差异 |
|---|---|---|
| Pfeiffer 等，Reinforced Imitation，2018 | 将局部激光与相对目标直接映射到运动命令，用 CPO 在训练中约束碰撞，并与固定碰撞惩罚比较。 | 作者还比较了专家示范预训练和纯 RL，并在差速机器人上验证。Stage 的两个训练臂均从同一循环策略出发。[作者论文第 III–IV 节](https://las.inf.ethz.ch/files/pfeiffer18reinforced.pdf) |
| Wu 等，MetaUrban，ICLR 2025 | 静态无预建地图 PointNav，使用激光、自车状态与导航信息，输出连续加减速及转向。普通 PPO／PPO-Lag 的 Test 成功率为 66%／60%，累计成本 0.51／0.41；Unseen 成功率 49%／60%，累计成本 0.78／0.53。 | 碰撞可继续行驶，每个接触步计成本；成功按 1,000 步内完成给定路线的 95% 判定。累计成本不能换算成 Stage 的回合碰撞率。两个测试集的成功率变化方向相反。[原文表 1、附录 D.1](https://arxiv.org/html/2407.08725v2) |
| Gros 等，RARE，ICAPS 2024 RDDPS 工作坊 | 使用安全评估和 regret 估计，选择已访问的状态重启回合，把训练机会分配给需要改进的状态。 | 作者在离散的 Racetrack 与 MiniGrid 上检验。Stage 的问题是恢复固定训练前缀及连续循环状态，只用当前策略新采后缀更新，再从正常重置检验。[原文方法与实验](https://icaps24.icaps-conference.org/program/workshops/rddps-papers/Gros-RDDPS24.pdf) |
| Xu 等，ICRA 2023 | 同一导航基准分别研究 GRU／Transformer 记忆和拉格朗日安全训练。静态测试中，约束 TD3 与基线的成功率为 74% 和 65%，失败回合平均多存活 8.2 秒，成功穿越平均多用 1.1 秒。 | 表 II 的安全对照是单帧 MLP 上的 TD3。不能据此断言循环 PPO 有同样的收益，也不能把存活时间当作安全到达。[作者论文表 II](https://cs.gmu.edu/~xiao/papers/navbenchmark.pdf) |
| Chow 等，CoRL 2020（论文集 2021） | 差速车依据局部激光、相对目标和速度导航，单独约束碰撞冲击能量。论文将训练所得策略部署到实体 Fetch。 | 方法包括参数或动作投影。第 5 节导航图实际比较普通 DDPG、DDPG-Lagrangian 及安全 DDPG；其余控制任务的 PPO 结果须单独看待。[论文第 5 节、图 3–6](https://proceedings.mlr.press/v155/chow21a/chow21a.pdf) |
| CLI-PPO，Sensors 2026 | 无图避障中已使用局部激光、相对目标和 LSTM-PPO，并报告普通 PPO 与记忆、课程、好奇心的消融。 | 全向底盘输出三维连续命令，训练使用混合奖励。十障碍条件下，完整模型三种子平均成功率为 62.72%，去掉 LSTM 而保留好奇心与课程时为 63.83%；此条件不足以单独归功于记忆。[作者论文与消融](https://www.mdpi.com/1424-8220/26/19/6098) |
| He 等，IROS 2026 录用 | 用局部激光与相对目标做约束导航，五个训练种子分别评估十个固定起终点，并区分碰撞率、成功率和训练后验证指标。 | 论文采用 TD3、成本回报分布估计与尾部风险约束，每步进入危险距离也计成本；固定起终点本身不能说明策略具有未见场景泛化能力。[作者论文第 V 节](https://arxiv.org/html/2605.14174) · [录用信息](https://arxiv.org/abs/2605.14174) |

**Stage 已测到哪里。** 原固定静态面板上，冻结 T786 与归档 T501 各有 384/407 项安全到达，逐项四获四失。T786 有 16 次碰撞、7 次超时，最长组 0/8。这一面板给出训练前已有能力和回退位置。困难前缀在线 PPO 应另报同前缀、自主正常重置和留出家族的到达结果；手工替换转向、交接策略得到的闭环差异仅作为诊断。[407 项独审分组](STATIC_RESULTS.md) · [续行采样与正常重置对照](../END_TO_END_RL_PREFIX_CONTINUATION_DRAFT.md)

**安全小试还缺什么。** 两臂从同一 T786 正常重置，每臂在两个训练根各采四回合，共用随机流和更新预算。安全臂用整回合首次原生碰撞的二值成本调整乘子。冻结验收为另列的十项，门槛是至少少碰撞两项、安全到达数不降、两个保留根均安全到达。已启动的首波四次尝试在 179 个物理步后因线程亲和性检查停发，零完整回合、零更新；恢复入口尚未完成资源准入。两臂效果均缺测，十项即使过门也仅支持独立复验。本次核读的论文已覆盖困难状态恢复、循环无图 PPO 和碰撞约束对照；Stage 仍需以实际完成的配对及独立重复来支撑其具体贡献。[配对小试协议](../memory_weighted_fork/SAFETY_PPO_PAIRED_PILOT_PREREG_DRAFT.md) · [原生停发与恢复记录](../../RESEARCH_STATUS.md)
