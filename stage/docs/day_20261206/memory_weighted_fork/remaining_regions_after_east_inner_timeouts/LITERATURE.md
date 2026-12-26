# 本轮筛查的文献与实现核对（2026-12-09）

上轮两臂最近到目标 0.244034 和 0.230575 米，最近点车头偏角约 95°，随后都退离并完整超时。本轮将两条轨迹纳入排重，并优先用起终点独立、末段回波结构不同的一个训练根复核：在原净空和早见门下，两冻结策略是否能产生不同终局。[上轮端点](../east_inner_staggered_posts_terminal_box_endpoints/closure_addendum/TERMINAL_READBACK.md)

- 查看 C²A 作者项目页的摘要、刚体／关节模型例子和 C++ 实现入口。Stage 沿用已审连续参考段、逐几何保守包络和实测轨迹覆盖，无需移植网格算法。[作者项目与实现](https://graphics.ewha.ac.kr/projects/details/c2a/)
- 查看 Simchowitz 等 COLT 2025 正式摘要中的连续动作模仿反例。其结果表明某些系统中小动作误差可累积成大闭环误差。本轮沿用 Stage 的 48 束局部观测、0.2 秒决策频率和真实终局，不用动作、位置或最近点差值替代异终局证据。[正式摘要](https://proceedings.mlr.press/v291/simchowitz25a.html)
- 核对 CoRL 2018 CAPs 第 3 节模型、动作选择和第 4 节输入说明及作者实现。论文用预期动作序列预测视觉等传感事件，再用在线 MPC 选动作。后续 Stage 基线可参照事件预测，运行时仍按单 Actor 和局部观测合同执行。跨家族预测须待完整反向家族和同前缀证据。[论文](https://proceedings.mlr.press/v87/kahn18a/kahn18a.pdf) · [作者代码](https://github.com/gkahn13/CAPs)
