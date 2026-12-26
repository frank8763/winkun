# 本轮资格筛查的文献与实现对照

前一固定根的最大同时钟位置差为 1.93 厘米，两臂均安全到达。该失败于异终局门的证据支持保留两条轨迹作排重，并把新根的几何资格与闭环终局分开检验。连续覆盖和障碍净空只用于离线资格。

- 查看 Wang 等 2021 年 TOG 论文第 6 节及结论、作者基准与 MIT 实现说明。论文针对线性化三角形轨迹，最小分离查询仍可能产生保守误报。本轮继续采用 Stage 的路径覆盖盒和既有全车包络，不移植三角网格算法。包络失格只按本协议记为资格不足。 [论文](https://cims.nyu.edu/gcl/papers/2021-CCD.pdf) · [作者实现](https://github.com/Continuous-Collision-Detection/Tight-Inclusion)
- 查看 Simchowitz 等 COLT 2025 正式摘要。其连续动作反例涉及模仿策略的长时执行误差，支持把已存动作或位置差和实际终局分列。Stage 使用 48 束局部观测、0.002 秒物理步和 100 步保持的冻结端点，该论文本身不预测这两个策略在新根上的优劣。 [COLT 论文页](https://proceedings.mlr.press/v291/simchowitz25a.html)
