# 东南偏移双超时的文献依据

- **闭环端点。** Simchowitz、Pfrommer 与 Jadbabaie（COLT 2025，定理 1）在动力学对学习者未知的构造中使用指数收缩的专家闭环和光滑确定性专家。结果表明，光滑确定性模仿策略的闭环执行误差相对专家数据分布上的匹配误差可随时域指数放大至一定上限。对 Stage，即便两策略在同一状态输出相近动作，或两条轨迹的有限样点彼此接近，端点仍须通过原生终止标志和目标余量核验。该定理讨论特定模仿学习问题，无法给出两冻结策略的误差率或超时归因。 [COLT 论文](https://proceedings.mlr.press/v291/simchowitz25a.html) · [定理及假设](https://arxiv.org/html/2503.09722#S3.SS2)
- **连续几何。** Wang 等（ACM TOG 2021，第 4、5 节）给定线性顶点运动，对整段时间求顶点—面、边—边碰撞或最小分离。作者的 Tight Inclusion 实现以正确数值误差界为前提，`false` 可以排除该查询范围内碰撞，`true` 可能包含保守误报。Stage 的全车扫掠下界只约束锁定轨迹和几何包络内的净空。下界未过门时，几何结果不足以确认净空。参考路径通过也无法推出冻结策略会沿其行驶或到达。 [Wang 等论文及项目页](https://continuous-collision-detection.github.io/tight_inclusion/#paper) · [作者实现与参数约定](https://github.com/Continuous-Collision-Detection/Tight-Inclusion#usage)
- **末段接近。** Jagannathan、Zhu 与 Lewis（Robotica 1994）对非完整约束移动底座分别处理笛卡尔轨迹跟踪与给定末端朝向。对 Stage，这只支持将目标相对车头角用作末段诊断量。东南双超时最近距离为 0.269208／0.263287 米，目标相对车头角为 95.466°／95.394°，随后退离且未恢复，各自原生终局均为超时。最大同时钟位置差 0.062477 米。侧后方偏角描述这两次实测，无法单独识别因果，也不构成新的原生 GOAL 门槛。 [Jagannathan、Zhu 与 Lewis 原论文](https://doi.org/10.1017/S0263574700016878) · [Stage 原生端点记录](../offset_grid_southeast_box_post_endpoints/FINDINGS.md)

本条依据原论文和 Tight Inclusion 的作者实现。Simchowitz 论文页与作者刊物索引仅检得论文和讲义。零代码引入、零原生回合、零物理、零学习。
