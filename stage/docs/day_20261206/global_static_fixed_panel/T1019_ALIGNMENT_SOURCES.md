# 对齐与配对监督的依据和反证

2026-12-16。起点为 [E 的五个方向错误](T1018_RESPONSE_RESULTS.md)，以及 D、E 两轮加强监督均未改善整体误差。原代码 t1005_beams.clusters 取目标方位差作车身转角。Stage 环境 phase10_scene_e2e_env.py 的 _goal_state 表明该角还随平移变化。后方点到目标较远，转角误差可能被放大。此处是待检验的机制，不能据此将所有误差归因于测量。

- [Shan 等，LIO-SAM，IROS 2020](https://arxiv.org/abs/2007.00258) 与 [作者 imageProjection.cpp](https://github.com/TixiaoShan/LIO-SAM/blob/master/src/imageProjection.cpp) 中 imuDeskewInfo 给出角速度积分用于激光运动补偿的先例。此处自行实现六帧梯形法处理帧间角度，无新增 IMU、地图、因子图或点内去畸变。
- [轮速与陀螺短时里程计研究](https://arxiv.org/abs/2505.04438) 给出短时运动估计的相关依据和滑移风险。本试验直接使用已有观测横摆率，5 Hz 采样在转向突变时可能严重欠采样。稀疏后弧拟合与闭环续行也可放大误差。因而分开检验姿态、后方几何、响应和动作，保留旧法并给直接基线同一修正。
- [Nagalapatti 等，PairNet，ICML 2024](https://proceedings.mlr.press/v235/nagalapatti24a.html) 及 [作者仓库](https://github.com/nlokeshiisc/pairnet_release) 为配对损失先例。这里两个干预结果都能从模拟获得，不外推到观察性因果推断。旧四边损失提高交互权，开发对照仅加强两个正交主效应，检验交互权解释。

查阅范围为上述论文摘要、所列作者代码或仓库说明与本地实现，不声称穷尽、复现外部系统或首创积分算法。
