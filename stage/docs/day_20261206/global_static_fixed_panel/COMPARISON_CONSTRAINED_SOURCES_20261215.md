# Stage 与窄死胡同逃逸、DRIP 的比较边界

2026-12-15 · **Xiong 有可定位的作者部署权重，可以准备独立原场复核。DRIP 缺公开预训练权重，完整系统还需要全局路径和局部规划。** 本次只查阅论文、源代码、场景配置和 GitHub 元数据。未下载或加载权重，未安装依赖，未运行作者代码或新增 Stage 实验。当前 shell 未在 PATH 找到 `ros2`、`colcon`、`roscore`、`gazebo`，也没有 `/opt/ros`。原场运行能力尚未验证。

| 证据 | 场景与分母 | 可据此报告的结论 |
|---|---|---|
| [Stage T953](T953_PANEL_RESULTS.md) 与 [T954](T954_CROWD_RESULTS.md) | 固定静态、动态各 24 项，另有五人回放 4 项 | 同一冻结候选静、动各 23/24，五人 3/4。动态实际观测到移动柱的为 16/24。两个全场各有一次撞墙，五人有一次遮挡后碰撞。 |
| [Xiong 等，表 1](https://arxiv.org/html/2511.22338v1#S5) | 未见窄死胡同，180 个实例 × 5 次随机生成 | 作者报告逃逸成功率 71.85%，成功局平均 67.9 步，全部试验平均碰撞计数 5.14。不能从中推出全程零接触的成功率。 |
| [Pulicken 等，DRIP 表 I](https://dont-risk-it-planner.github.io/static/paper.pdf#page=7) | PEDSIM 大厅 35、45 人，每密度无附加噪声 100 次、带噪声 50 次 | 作者报告无噪声成功率分别 87%、85%，有噪声分别 82%、86%。两组人流、机器人和任务均与 Stage 不同。 |

以上结果分列来源，不能按百分比排高低。两篇论文在 Stage 上均未实测，缺测不计失败。

## Xiong 等，非完整约束下的窄死胡同逃逸

[论文 v1，第 4–6 节](https://arxiv.org/html/2511.22338v1)用可行前进、倒车轨迹包络生成有出口的窄死胡同，连续墙和间隔柱各有一类。SAC 从车载信息输出控制，适合讨论曲率约束下的转向及倒车。它测试的是静态逃逸，不能佐证人群预测能力。

**作者资产。** [主分支固定树](https://api.github.com/repos/gitagitty/cisDRL-RobotNav/git/trees/c537c2a8225653190ac9f0ac07c934fd0c930436?recursive=1)共 85 项、未截断，提交 `c537c2a8225653190ac9f0ac07c934fd0c930436`。[根许可为 MIT](https://github.com/gitagitty/cisDRL-RobotNav/blob/c537c2a8225653190ac9f0ac07c934fd0c930436/LICENSE)，未见另列模型许可。[部署入口](https://github.com/gitagitty/cisDRL-RobotNav/blob/c537c2a8225653190ac9f0ac07c934fd0c930436/src/drl_navigation_ros2/deploy.py#L22-L56)明确指定 [SAC_actor.pth](https://github.com/gitagitty/cisDRL-RobotNav/blob/c537c2a8225653190ac9f0ac07c934fd0c930436/src/drl_navigation_ros2/models/SAC/SAC_actor.pth)，路径为 `src/drl_navigation_ros2/models/SAC/SAC_actor.pth`，4,405,980 字节，Git blob ID 为 `121756e674b19cbea426ab9188a03d554c3b798f`。同目录另有 critic 及 target，部署仅需 Actor。Git 对象标识来自树元数据，不是文件 SHA-256。[权重变更记录](https://github.com/gitagitty/cisDRL-RobotNav/commits/main/src/drl_navigation_ros2/models/SAC/SAC_actor.pth)、[标签](https://api.github.com/repos/gitagitty/cisDRL-RobotNav/tags)和[发行页](https://api.github.com/repos/gitagitty/cisDRL-RobotNav/releases)未给出将该文件与表 1 绑定的版本凭据。

**部署与原场。** [README](https://github.com/gitagitty/cisDRL-RobotNav/blob/c537c2a8225653190ac9f0ac07c934fd0c930436/README.md)主要介绍生成场景和训练。[部署脚本](https://github.com/gitagitty/cisDRL-RobotNav/blob/c537c2a8225653190ac9f0ac07c934fd0c930436/deploy.sh#L8-L45)指向 ROS 2、Gazebo、[all_training.sdf](https://github.com/gitagitty/cisDRL-RobotNav/blob/c537c2a8225653190ac9f0ac07c934fd0c930436/src/robot_gazebo/worlds/all_training.sdf) 和 `deploy.py`。脚本会按进程名强制结束多个进程，不能直接在共享机运行。只读解析 [configs.json](https://github.com/gitagitty/cisDRL-RobotNav/blob/c537c2a8225653190ac9f0ac07c934fd0c930436/src/robot_gazebo/configs/configs.json) 得到 60 项，其中连续墙 30 项、稀疏柱 30 项。[重置逻辑](https://github.com/gitagitty/cisDRL-RobotNav/blob/c537c2a8225653190ac9f0ac07c934fd0c930436/src/drl_navigation_ros2/deploy_utils.py#L196-L221)按序取起点和目标，示范轨迹不进入控制。[部署循环](https://github.com/gitagitty/cisDRL-RobotNav/blob/c537c2a8225653190ac9f0ac07c934fd0c930436/src/drl_navigation_ros2/deploy.py#L35-L110)设置 60 局，检查 500 步上限时已经执行本拍动作。应另记实际步数。随附样例无法识别为表 1 的五批未见场景，重新生成也不能还原未公开的原批次。

**模型接口。** [雷达定义](https://github.com/gitagitty/cisDRL-RobotNav/blob/c537c2a8225653190ac9f0ac07c934fd0c930436/src/robot_gazebo/urdf/lidar.gazebo.xacro#L7-L25)为 10 Hz、全周 360 束。[预处理](https://github.com/gitagitty/cisDRL-RobotNav/blob/c537c2a8225653190ac9f0ac07c934fd0c930436/src/drl_navigation_ros2/deploy_utils.py#L301-L332)将无穷和大于 4 米的距离置为 4 米，顺序分 20 组，先拼全部最小值，再拼全部最大值。补上目标距离、相对方位余弦与正弦、上一拍线速度与角速度，共 45 维。[两层 1024 单元 Actor](https://github.com/gitagitty/cisDRL-RobotNav/blob/c537c2a8225653190ac9f0ac07c934fd0c930436/src/drl_navigation_ros2/deploy_utils.py#L64-L109)确定性取均值，输出有符号速度和归一化舵角。[动作换算](https://github.com/gitagitty/cisDRL-RobotNav/blob/c537c2a8225653190ac9f0ac07c934fd0c930436/src/drl_navigation_ros2/deploy.py#L65-L79)为 `v = a[0]`、`ω = v × tan(0.645 × a[1]) / 0.21`。模拟器以 [planar_move](https://github.com/gitagitty/cisDRL-RobotNav/blob/c537c2a8225653190ac9f0ac07c934fd0c930436/src/robot_gazebo/urdf/robot.gazebo.xacro#L12-L32) 接收速度指令，上一拍回填的是[换算后的速度](https://github.com/gitagitty/cisDRL-RobotNav/blob/c537c2a8225653190ac9f0ac07c934fd0c930436/src/drl_navigation_ros2/deploy_utils.py#L111-L143)。

**最关键的计分差异。** [到达判断](https://github.com/gitagitty/cisDRL-RobotNav/blob/c537c2a8225653190ac9f0ac07c934fd0c930436/src/drl_navigation_ros2/deploy_utils.py#L241-L247)只要求当前距目标小于 0.2 米且当前无碰撞。[部署终止条件](https://github.com/gitagitty/cisDRL-RobotNav/blob/c537c2a8225653190ac9f0ac07c934fd0c930436/src/drl_navigation_ros2/deploy_utils.py#L326-L332)允许此前有接触，计数达到 15、发生 crash 或到达才触发该判断。[训练侧阈值](https://github.com/gitagitty/cisDRL-RobotNav/blob/c537c2a8225653190ac9f0ac07c934fd0c930436/src/drl_navigation_ros2/SAC/SAC.py#L288-L297)为 10。[累计逻辑](https://github.com/gitagitty/cisDRL-RobotNav/blob/c537c2a8225653190ac9f0ac07c934fd0c930436/src/drl_navigation_ros2/deploy.py#L77-L106)把每拍碰撞布尔量求和再除以回合数，不能当成发生过碰撞的回合比例。复核时应另记首次接触、全程无接触到达、每局碰撞标志累计步数与真实接触事件数。

## Pulicken 等，Don’t Risk It!（DRIP）

[署名预印本 v1](https://arxiv.org/abs/2610.40050v1)与[项目页](https://dont-risk-it-planner.github.io/)对应同一标题。下表取自[项目论文第 V 节及表 I](https://dont-risk-it-planner.github.io/static/paper.pdf#page=6)。差速 Turtlebot2 配 270° 雷达，在 90 秒内无碰撞到达才计成功。噪声为独立高斯测距扰动，标准差 0.05 米。原表没有把失败项拆成碰撞与超时。

| 大厅人数 | 雷达条件 | 成功率 | 平均时间（秒） | 平均路程（米） | 平均速度（米/秒） |
|---:|---|---:|---:|---:|---:|
| 35 | 常规 | 87% | 12.1 | 4.83 | 0.394 |
| 45 | 常规 | 85% | 13.0 | 4.82 | 0.376 |
| 35 | 带噪 | 82% | 12.9 | 4.67 | 0.357 |
| 45 | 带噪 | 86% | 13.4 | 4.87 | 0.356 |

**权重和许可。** [固定树](https://api.github.com/repos/dont-risk-it-planner/drip/git/trees/d4832586f555e950e5d4cea86338f4b4c1457c12?recursive=1)为 `d4832586f555e950e5d4cea86338f4b4c1457c12`，65 项、未截断。未见模型文件或根 LICENSE，[ROS 包](https://github.com/dont-risk-it-planner/drip/blob/d4832586f555e950e5d4cea86338f4b4c1457c12/ros/risk_dwa_local_planner/package.xml#L4-L12)单独声明 MIT，不据此推定所有组件或权重许可。[分支](https://api.github.com/repos/dont-risk-it-planner/drip/branches)只有 main，[标签](https://api.github.com/repos/dont-risk-it-planner/drip/tags)及[发行列表](https://api.github.com/repos/dont-risk-it-planner/drip/releases)为空。[仓库忽略 checkpoints/](https://github.com/dont-risk-it-planner/drip/blob/d4832586f555e950e5d4cea86338f4b4c1457c12/.gitignore#L5-L7)，[默认路径](https://github.com/dont-risk-it-planner/drip/blob/d4832586f555e950e5d4cea86338f4b4c1457c12/mpc/config.py#L124-L126) `checkpoints/drip_dist.ckpt` 是[两阶段训练](https://github.com/dont-risk-it-planner/drip/blob/d4832586f555e950e5d4cea86338f4b4c1457c12/README.md#training)生成的文件。[节点加载](https://github.com/dont-risk-it-planner/drip/blob/d4832586f555e950e5d4cea86338f4b4c1457c12/ros/risk_dwa_local_planner/scripts/risk_dwa_node.py#L109-L125)需要该文件。作者示例生成 10 万合成样本，论文训练数据约 50 万合成和 75 万真实样本。按示例复训要单列，无法验证原权重成绩。

**原场与接口。** [作者导航说明](https://github.com/dont-risk-it-planner/drip/blob/d4832586f555e950e5d4cea86338f4b4c1457c12/README.md#navigation)使用 ROS Noetic、Gazebo、[Pedsim](https://github.com/TempleRAIL/pedsim_ros_with_gazebo)、[robot_gazebo](https://github.com/TempleRAIL/robot_gazebo) 和 Turtlebot2，分别启动 `risk_dwa_nav.launch` 和 `risk_dwa_node.launch`，再在 RViz 点选目标。[默认场景](https://github.com/dont-risk-it-planner/drip/blob/d4832586f555e950e5d4cea86338f4b4c1457c12/ros/risk_dwa_local_planner/launch/risk_dwa_nav.launch#L15-L55)为 `eng_hall.xml` 和 `eng_hall.world`，未见表 I 各组的逐例起终点与噪声种子清单。[模型](https://github.com/dont-risk-it-planner/drip/blob/d4832586f555e950e5d4cea86338f4b4c1457c12/mpc/lidar_model.py#L13-L103)用 1 秒内 10 帧按位姿对齐的 60×60 俯视占据网格和本车速度，预测未来 2 秒 20 帧占据，并为候选轨迹估计净空分布和风险。[DWA 每秒重规划 10 次](https://dont-risk-it-planner.github.io/)，[ROS 节点](https://github.com/dont-risk-it-planner/drip/blob/d4832586f555e950e5d4cea86338f4b4c1457c12/ros/risk_dwa_local_planner/scripts/risk_dwa_node.py#L416-L457)还读入 NavfnROS 全局路径，配合 pure pursuit 子目标，输出差速速度指令。即使取得模型，直接使用完整栈仍违反 [Stage 单 Actor、无规划器和路点约束](T952_TRIAL_PROTOCOL.md)。

## 同场比较的判定

- **Xiong** 可以优先考虑冻结作者 Actor 的独立诊断。若用 [Stage 48 束、270°、每 0.2 秒决策的接口](T900_PAPER_PLANNING.md)，原网络的后向视野会缺失，速度命令也要映射到实际驱动与转向。补齐后视真值属于额外信息。保留原传感器的版本与受限观测移植版须分别报告。
- **DRIP** 当前只列原文基准。只用风险网络或去掉路径与 DWA 均改变方法，不能冠以原版 DRIP 实测。后续若单独验证预测模块，须按相同历史、候选和净空真值比较预测误差，不能用预测误差代替闭环到达。
- **共同终局** 应在相同车身、感知、起终点、对手、控制周期、时限和终止优先级下逐例配对。先报无接触到达、碰撞、超时、越界和缺测，再在双方都到达的集合比较用时和路程并给出分母。作者原始指标单列。本文未登记或启动此类试验。
