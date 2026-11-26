# 端到端强化学习导航：一手来源核验

日期：2026-11-26。范围：Stage 文献调查；没有启动训练、仿真、模型修改或新评估。本文核验论文全文、作者主页和作者源码；不把检索摘要当作已读全文，不使用 Phase 研究证据。

## 判断口径与结论

确实存在“距离传感器/深度图 + 相对目标 → 神经网络 → 连续速度”的强化学习导航；这不是尚无人做过的方向。必须分别回答：①运行时动作是否由一个策略产生，②感知编码器是否参加 RL 更新，③最终目标是否被规划器切成路点，④定位是否仍使用地图，⑤有没有顺序学习后旧任务复测。前四项互不等价，普通未见环境测试也不能回答第五项。

以下七项分为直接证据、条件证据和明确排除项；它们不是七个都满足最严格契约的成功案例。

## 1. Tai、Paolo、Liu，IROS 2017：直接传感器到连续动作，定位有条件

[论文全文：Virtual-to-real Deep Reinforcement Learning: Continuous Control of Mobile Robots for Mapless Navigation](https://arxiv.org/html/1703.00420)。§III-B/C、§IV。

- 输入是 10 个稀疏距离、前一时刻的二维速度、目标在车体坐标系中的距离和角度；三层 MLP 输出连续线速度/角速度。采用异步 DDPG，从零 RL 训练，不需要示范或冻结预训练编码器。
- 控制策略不接收占据地图或全局路径。实机相对目标由 AMCL 定位计算，所以不能把整套实机系统说成“完全不使用地图/不需要定位”。
- 在未见仿真环境及 Kobuki/TurtleBot 实机测试；仿真展示依次访问 10 个目标，不能冒充单一任意远目标的普遍长程保证。Move Base 是比较基线，不能误写成学习策略的运行时规划器。
- 没有按“学习新任务→旧任务保持率”报告持续学习实验；它证明路线存在，不证明解决遗忘。

## 2. Long 等，ICRA 2018：原论文是端到端 PPO，多机器人仿真

[原论文全文：Towards Optimally Decentralized Multi-Robot Collision Avoidance via Deep Reinforcement Learning](https://arxiv.org/html/1709.10082)。§IV-A/B/C、§V。

- 输入为三帧 512 线 2D 激光、相对目标、当前速度；卷积网络直接输出连续线速度/角速度分布。策略和价值网络分别训练，CNN 包含在 PPO 策略优化中，没有冻结视觉骨干。
- 多场景、两阶段集中训练/分散执行；原文执行公式直接由观测产生速度，没有全局规划路径/路点输入。
- 原论文评估是 Stage 多机器人仿真，含未训练场景、异构尺寸及 100 机器人展示；每个定量测试重复 50 次。不能因此声称完成了真机验证或持续学习抗遗忘验证。
- **版本边界**：扩展论文 [Fan 等，1808.03841](https://arxiv.org/abs/1808.03841) 明确加入 hybrid control framework 并报告实机；[Long 作者主页](https://pxlong.github.io/) 分列 ICRA2018 与 IJRR2020。不能把扩展版的混合控制实机表现归给原版纯策略。本文未核验一个与原版逐提交对应的公开部署仓库，不能保证任意同名复现没有 fallback。

## 3. Cimurs、Lee、Suh，Electronics 2020：深度图到连续动作的完整网络 RL

[原文：Goal-Oriented Obstacle Avoidance with Deep Reinforcement Learning in Continuous Action Space](https://www.mdpi.com/2079-9292/9/3/411)。§3–6。

- CDDPG 输入十帧 80×64 深度图和相对目标极坐标，输出连续线速度/角速度；深度可分离卷积参与整个网络训练。作者明确说明网络整体可在仿真训练，再直接转移实机。
- 训练使用 Gazebo/Pioneer，目标相对位置通过里程计估计；报告仿真和真实深度相机机器人，含复杂形状及动态障碍。没有运行时全局路径输入的控制契约。
- 约 3000 回合、55 小时是该论文配置，不能用于推断本项目需要相同步数。没有顺序任务遗忘矩阵或旧任务保持检验。
- 缩写是 **CDDPG**。本次对“DDL-DDPG”精确检索没有核实到对应一手论文，不能无依据把这两个名称等同。

## 4. Cimurs 作者 TD3 仓库：可逐行检查的小型连续导航实现

[作者仓库](https://github.com/reiniscimurs/DRL-robot-navigation)；[训练源码](https://raw.githubusercontent.com/reiniscimurs/DRL-robot-navigation/main/TD3/train_velodyne_td3.py)；[测试源码](https://raw.githubusercontent.com/reiniscimurs/DRL-robot-navigation/main/TD3/test_velodyne_td3.py)；[环境源码](https://raw.githubusercontent.com/reiniscimurs/DRL-robot-navigation/main/TD3/velodyne_env.py)。这是检查时 main 的代码，链接非不可变提交。

- 20 个激光分区 + 目标距离/方向 + 两个上次动作，合计 24 维；800/600 隐层 MLP 输出两个连续动作。测试脚本是 get_action→幅度映射→env.step，没有全局路径规划器或路点生成。
- Actor 的全部参数由 TD3 更新，无冻结编码器。训练默认包含近障碍时的持续随机动作探索覆盖；这是训练辅助，测试循环未采用该覆盖。
- 仓库说明对应 Gazebo 实现，不能单凭演示 GIF 或 README 推导统计泛化结果。仓库引用 RA-L2022《Goal-Driven Autonomous Exploration Through Deep Reinforcement Learning》；这个代码中的局部目标控制器和论文完整探索栈需要区分，不能把全文导航栈默认当作没有目标生成模块。
- 未见顺序学习抗遗忘协议。作者还有 [ROS2 的 SAC/TD3 实现](https://github.com/reiniscimurs/DRL-Robot-Navigation-ROS2)，存在性不等于本地已运行复现。

## 5. Taheri、Nekoui，2024：小型 LiDAR 连续 PPO 实现，有仿真范围限制

[论文全文：Deep Reinforcement Learning with Enhanced PPO for Safe Mobile Robot Navigation](https://arxiv.org/html/2405.16266)；[作者项目页](https://hamidthri.github.io/projects/navbot-ppo/)。§III-B–E、§IV、§VII。

- 30 个激光读数以每组三个最小值压成 10 维，再加入相对目标和运动状态等形成 16 维；输出连续线/角速度。本文训练 Actor–Critic，不是冻结大模型特征后只训练一个导航头。
- 作者项目说明策略直接充当 motion planner，不使用 SLAM、全局地图或传统规划器；这是比只在标题出现“mapless”更明确的部署接口说明。
- 论文报告 10×10 m Gazebo 的空场和障碍环境；没有相应真机结果和持续遗忘实验。因此只能用作实现路线及仿真例子，不能作为已解决现实复杂导航/遗忘的强证据。未本地安装或重现作者代码。

## 6. BMTD3，2025 在线发表／2026 卷次：近期候选，细节未完整核验

[出版社一手页](https://link.springer.com/article/10.1007/s10846-025-02348-8)；[论文明确链接的作者代码](https://github.com/zhanghhnb/BMTD3)。出版页给出的在线日期为 2025-12-26，卷次为 2026。

出版社摘要明确采用 TD3、BiGRU、multi-head attention，报告静态/动态仿真和不依赖预建地图。**本文只读到出版社摘要、书目信息和代码可用性声明，未完整审计 PDF/源码**，故不确认输入维数、全编码器更新、运行时 fallback、真机或持续学习指标。可作为下一步全文核验候选，不能列成最严格契约已证的成功案例。

## 7. Xie 等，ICRA 2018：训练辅助有用，但严格运行时契约应排除实机演示

[论文全文：Learning with Training Wheels: Speeding up Training with a Simple Controller for Deep Reinforcement Learning](https://arxiv.org/html/1812.05027)。§III、§V-D。

训练中由学习器和 PID 控制器可切换地产生行为，最后可去掉 PID；因此不是“从未使用教师/传统控制器的纯探索 RL”。更关键的是 §V-D 的真实实验使用既有地图 AMCL 和全局规划器，把路径上的点依次转成局部目标交给网络。故它支持“RL 局部控制器可学习”，**不支持“单一最终目标、没有全局规划器/路点的完整实机导航”**。不应因标题或 end-to-end 用语而把它算进严格对照。没有持续学习旧任务保持验证。

## 对本项目可作与不可作的推断

可作：sensor-to-continuous-action、整个小型感知控制网络参加 RL、无运行时路径规划器的策略确已出现，至少上面原始论文和作者测试代码给出了可检查实例。无需把“大冻结编码器＋小头”当作唯一既有路线。

不可作：这些普通导航论文没有据此证明“连续学新任务不遗忘”；未见环境泛化、历史帧记忆、BiGRU、经验回放、重用旧数据与持续学习旧任务保持是不同的实验主张。本文没有证明任何机制是 Stage 当前遗忘的原因，也没有据文献启动新实验、扩大预算或宣称创新成立。

## 8. DD-PPO，ICLR2020：视觉端到端 RL 的强存在性证据，任务与成本不能混同

[原论文](https://arxiv.org/abs/1911.00357)、[作者机构页](https://ai.meta.com/research/publications/dd-ppo-learning-near-perfect-pointgoal-navigators-from-2-5-billion-frames/)、[官方实现及模型说明](https://raw.githubusercontent.com/facebookresearch/habitat-lab/main/habitat-baselines/habitat_baselines/rl/ddppo/README.md)。RGB-D/深度与 GPS+Compass 支撑 PointGoal 导航，ResNet 加 LSTM，使用 PPO 分布式训练。其 25 亿交互步/64GPU/不足三天配置是规模化证明，不是本机 CPU 小预算能直接照搬的承诺，也不是本项目连续动作或物理微步的等价预算。

官方 README 明确模型评估使用 sampled actions，部分检查点曾见过 MP3D val/test，均有显式警示。必须选择与评估拆分匹配的检查点；不能把该成功率归给确定性均值策略，更不能用它证明抗遗忘。

## 9. GUIDE，2026 预印本：学习空间记忆，仍有底层运动控制器

[原文](https://arxiv.org/html/2606.10832v1)、[作者项目页](https://guide-navigation.github.io/)。该版本 2026-06-09 提交。深度与本体历史、初始目标信息经 PPO 导航策略输出 twist；空间锚预测辅助学习内部方向信息，不连续输入外部相对目标。仿真和四足真机均有报告。

§3.2 说明导航层 10Hz、独立低层运动控制器 50Hz，因此不能称单一网络从相机直达关节动作；附录还说明命令 EMA 和幅度/变化率限制。本文只核实原文与项目页，没有核实可运行作者代码或完整训练资源。这是研究长期空间记忆的线索，不是持续学习跨任务保持的证据。

## 10. JESSI、NavRL：近期 RL 导航有进展，但安全模块边界必须公开

[JESSI 原文，2026-10-05 预印本](https://arxiv.org/html/2610.05733v1)：原始激光到连续动作，先感知预训练再联合 PPO 与监督辅助感知训练；同时带确定性安全 bounding，不可把所有安全改善归给纯神经策略。

[NavRL 作者仓库，RA-L2025](https://github.com/Zhefan-Xu/NavRL)：提供 Isaac 训练、模型和 ROS 部署；ROS1 运行 perception/safety，ROS2 safe_action 标为 optional。其飞行任务、速度控制和安全模块与 Stage 契约并不相同，不能称无需核查即可替换当前算法。

## 11. 持续学习应单独对齐的基线

- [CLEAR，NeurIPS2019 原文](https://proceedings.neurips.cc/paper_files/paper/2019/file/fa7cdfad1a5aaf8370ebeda47a1ff1c3-Paper.pdf)：混合新 on-policy 与旧 off-policy 经验，V-trace 修正并做行为及价值保持；不需要任务身份。最近 Stage 的联合新旧采集加旧均值 KL 不等于完整 CLEAR，不能把其失败当 CLEAR 已被反证。连续动作、clip 密度、循环历史和有限回放必须另作正确适配。
- [CORA 作者平台](https://github.com/agi-labs/continual_rl)与[会议页](https://conf-2022.lifelong-ml.cc/poster_4)：提供持续 RL 的基线、指标和明确任务序列；适合参考评估协议，不是本项目已经复现。
- [DaCoRL 原文](https://arxiv.org/abs/2209.00347)：上下文推断、可扩展多头和知识蒸馏，在导航与控制任务评估。其扩容及上下文选择不满足当前固定容量单策略的同条件比较，不能因其结果好便称问题已解决。
- [C-Nav，NeurIPS2025 原文](https://arxiv.org/html/2510.20685v1)：§3 定义训练数据为专家演示轨迹；其特征蒸馏/回放有参考价值，但该结果不是纯在线连续控制 RL 的直接证据。物体类别导航也不同于当前几何起点迁移。

## 对 Stage 下一步的具体判断（研究建议，未注册、未启动）

现有结果不能判定整条端到端 RL 导航路线不可行。最近 T721–T729 的主体/GRU 冻结、20198 参数残差头、每臂48正式 Actor/Value更新，是特定可塑性与预算条件；既不能证明冻结表征就是根因，也不能代替全网络学习能力的检验。更早历史亦有其他全参数训练尝试，不能声称项目从未做过全网络 RL。

建议先停止本夜组合候选的继续拼接，完成独立可学习性资格后再做遗忘方法：

1. 选择一个可逐行核验的传感器到连续动作小网络基线，明确编码器和循环层是否训练，固定标准 RL 实现与任务集合。先单独获得新任务能力，不加入旧任务保持惩罚；来源中已有完全同条件合格证据须复用，避免重复消费。
2. 同容量、同感知、足够预算下做新旧联合参考，检查一个单一策略是否能兼顾两组；这是经验参考而非理论上限。两者都弱时，应诊断学习/观测/任务难度，不能给遗忘机制背锅。
3. 只有上述资格通过，再比较顺序微调、标准回放以及正确适配的 CLEAR。预先固定容量、回放字节、交互与更新预算，多训练 seed；每阶段测试全部旧任务、新任务与留出布局，报告 BWT/遗忘、新任务学习速度、碰撞和成本。

随机策略与确定性策略可分别评估，但必须事前声明并配对检查安全性；当前不合格的确定性结果不能被训练期带噪成功替代。未知地图泛化与同地图已曝光起点仍须分开。原 T698、所有 FAILED、缺测和原始证据保持，不承诺某个替换算法必胜或顶刊录用。

补充来源归属核验：[Acmece/rl-collision-avoidance](https://github.com/Acmece/rl-collision-avoidance) README 明确实现者非论文作者或其研究组。它可以作为第三方复现线索，不能称 Long 作者官方源码。
