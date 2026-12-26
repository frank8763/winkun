# 偏移网格筛查的文献依据

2026-12-09。范围限于西内带双到达后的 Stage 离线区域筛查。上一轮的 84 条路线、18,383 个覆盖盒和关闭根身份作为排重基准。仅改变受检区域覆盖，沿用连续分离、起终点、场界和身份门槛。筛查调用外部代码、MuJoCo 原生接口、物理步进、策略前向和训练更新的次数均为零。 [Stage 上轮筛查结果](../remaining_regions_after_west_inner_arrivals/FINDINGS.md)

- **连续覆盖。** Wang 等在论文第 1、3、6、8 节用线性运动的三角网格说明离散时刻检查会漏掉中间接触，并量化了保守包含带来的误报。Stage 沿用对每段轨迹和整格的保守连续覆盖与距离下界，格中心和离散轨迹点无法约束中间与边缘。下界未达门槛表示本筛查无法证实所需分离，也可能来自外包络过宽，不能据此判定真实碰撞或不可达。论文算法、数值保证和基准数据的适用范围限于论文自身设定。 [Wang 等，ACM TOG 2021，作者全文](https://continuous-collision-detection.github.io/tight_inclusion/CCD-benchmark-paper-350ppi.pdf)
- **原 48 束见证。** MuJoCo 用指定起点和方向求符合过滤条件的最近相交表面。改变原点、改用扇区平均或重采样会改变相交判定，也可能改变最近表面的身份。后续静态见证沿用 Stage 车头前偏 0.48 米、高 0.36 米的射线原点、原 48 个相对方向、过滤规则和限距。有限束见证的结论限于这些指定射线，全车净空由连续几何界单独约束。 [MuJoCo 射线 API](https://mujoco.readthedocs.io/en/latest/APIreference/APIfunctions.html#mj-ray) · [MuJoCo 射线源码](https://github.com/google-deepmind/mujoco/blob/main/src/engine/engine_ray.c) · [Stage 原射线定义](../../../../experiments/t817_direction_control/memory_weighted_north_suffix_ray_transition.py)
