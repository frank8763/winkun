# T502 单圆柱小幅运动的文献依据

在固定 24 项 T502 任务中，将每项唯一移动圆柱的振幅从 **0.45 m 降为 0.25 m**，保持 12 s 周期、原位起步、运动方向及半径 0.25–0.28 m，是一个有明确几何尺度的缓动态对照。0.25 m 约为该圆柱半径的 **0.89–1.00 倍**，两个极值中心相距 0.50 m。以下一手基准支持使用预定运动及分级比较，查阅的论文和代码均未给出可直接用作 T502 标准的正弦振幅。 [T502 原任务清单](DYNAMIC_T502_ROSTER.json)

| 同一周期 12 s | 单侧振幅 | 峰间位移 | 峰值速度 `2πA/T` | 圆柱沿运动轴的总扫掠宽度 `2(r+A)` |
|---|---:|---:|---:|---:|
| 原动态 | 0.45 m | 0.90 m | 0.236 m/s | 1.40–1.46 m |
| 小幅动态候选 | 0.25 m | 0.50 m | 0.131 m/s | 1.00–1.06 m |

由清单的单轴正弦函数直接计算。固定周期时，幅度、峰速与峰值加速度均下降 44.4%。这组对照测的是正弦扰动整体缩小后的闭环结果，位移范围与速度的作用仍耦合。固定圆柱中心、半径和方向时，小幅档的完整几何扫掠区域包含在原扫掠区域内。 [T502 原任务清单](DYNAMIC_T502_ROSTER.json) · [原动态几何和观测约定](OVERNIGHT_STATIC_TO_DYNAMIC.md)

## 三个一手基准

- **DynaBARN（Nair 等，SSRR 2022）。** §II-B 和 §III-A 使用按时间戳预定轨迹、对机器人与其他障碍均不作反应的圆柱。Fig. 3 圆柱半径为 0.50 m，作者源码的碰撞与可视模型均写明 0.50 m。20 × 20 m 场内可生成跨场轨迹，Fig. 1 示例从 `(10, 0)` 到 `(-10, -10)`，端到端约 22.36 m。表 I 的简单档分段速度为 0.5–1.0 m/s，困难档为 1.0–2.0 m/s。作者生成器要求传入速度上下界，按 0.1 m/s 间隔的候选分段速度进行带权抽样，并以路段长度除以段速取得时戳。插件循环时长取首末时戳差，源码中“10 秒”的注释与实际传参不同。生成器未定义单一正弦振幅或固定时长。Fig. 2 的简单档有 5–10 个障碍，表 I 的简单档速度下限约为 T502 小幅档峰速的 3.8 倍。§IV 的学习基线还接收 Dijkstra 全局规划器提供的局部目标，因此绝对成功率没有直接可比性。 [作者论文 §II-B、§III-A、表 I、Figs. 1–3、§IV](https://www.cs.utexas.edu/~xiao/papers/dynabarn.pdf) · [圆柱 SDF 模板](https://github.com/aninair1905/DynaBARN/blob/791d977935f47b3ae5fc265a7d64e806337d7141/create_plugin_polynomial.py#L87-L130) · [生成参数与插件时长](https://github.com/aninair1905/DynaBARN/blob/791d977935f47b3ae5fc265a7d64e806337d7141/create_plugin_polynomial.py#L174-L206) · [边界路径与段速代码](https://github.com/aninair1905/DynaBARN/blob/791d977935f47b3ae5fc265a7d64e806337d7141/polynomial_fit.py#L83-L161)
- **MetaUrban（Wu 等，ICLR 2025）。** §3、附录 B.3 和 D.2 从可行走区随机选取起终点，用 ORCA 与 Push and Rotate 联合生成多种移动体轨迹。现有代码的行人管理器会在走完一批轨迹后从上批终点出发重新抽目标。公开规划配置写入 `size=0.3`、`movespeed=1`，物理角色示例 `SimplePedestrian` 的圆柱半径为 0.35 m。规划速度参数没有用于给实际回放速度定值，管理器依据轨迹相邻帧位移和物理步时长确定动画速度。§4.1 的 0.2 m 是接近惩罚阈值，附录 D.2 的成功条件涉及完成 95% 的路线。§4.3 报告动态体密度增加时成功率明显下降，因此单柱对照的证据范围只覆盖低密度干扰。 [论文 §3、§4.1、§4.3、附录 B.3、D.2](https://proceedings.iclr.cc/paper_files/paper/2025/file/ad63cdaffe7c95c5f9c12276cdd893f9-Paper-Conference.pdf) · [轨迹播放与续采样](https://github.com/metadriverse/metaurban/blob/6b8ff9aa48dd27d5c57fa1c712db520732f11fa9/metaurban/manager/humanoid_manager.py#L177-L205) · [规划模板参数](https://github.com/metadriverse/metaurban/blob/6b8ff9aa48dd27d5c57fa1c712db520732f11fa9/metaurban/policy/orca_planner_utils.py#L22-L37) · [行人半径](https://github.com/metadriverse/metaurban/blob/6b8ff9aa48dd27d5c57fa1c712db520732f11fa9/metaurban/component/agents/pedestrian/pedestrian_type.py#L83-L91) · [物理圆柱](https://github.com/metadriverse/metaurban/blob/6b8ff9aa48dd27d5c57fa1c712db520732f11fa9/metaurban/component/agents/pedestrian/base_pedestrian.py#L2457-L2468)
- **CrowdNav（Chen 等，ICRA 2019）。** §IV-A 设行人在半径 4 m 的圆周附近出发并走向对径点，名义起终点相距约 8 m。作者的默认配置固定 5 人，每个行人半径 0.30 m、优选速度 1 m/s，使用坐标观测。默认行人之间相互响应，机器人对行人不可见。论文还测试了机器人可见条件，ORCA 的报告成功率在两种条件分别为 43% 和 99%。两设置的奖励与舒适距离也有变化，数值差不能单归于可见性。这里的圆柱尺寸与 T502 接近，跨场位移、交互与观测条件差异明显。 [论文 §IV-A、§IV-B、表 I–II](https://arxiv.org/pdf/1809.08835#page=4) · [默认环境配置](https://github.com/vita-epfl/CrowdNav/blob/20d678085c06831e658a65b9e20c8bb6f6ecdc10/crowd_nav/configs/env.config#L16-L37) · [穿越圆生成](https://github.com/vita-epfl/CrowdNav/blob/20d678085c06831e658a65b9e20c8bb6f6ecdc10/crowd_sim/envs/crowd_sim.py#L155-L176) · [可见性处理](https://github.com/vita-epfl/CrowdNav/blob/20d678085c06831e658a65b9e20c8bb6f6ecdc10/crowd_sim/envs/crowd_sim.py#L322-L328)

## T502 结果的解释边界

保留同一冻结 T786、同一任务 ID 和圆柱几何、起终点、原初相及现有局部 120 维观测。对照仍以 24 个固定任务为分母，逐项报告安全到达、碰撞、超时、越界及工程缺测，并把圆柱雷达命中、最小净距及实际接触对象与终局同时呈现。遇障时刻、占用扫掠区的位置及机器人自身的接近速度共同决定局部难度。即使扫掠区域缩小，固定相位与闭环路径的耦合也使逐项难度未必单调下降。 [T502 原任务清单](DYNAMIC_T502_ROSTER.json) · [原动态测量约定](OVERNIGHT_STATIC_TO_DYNAMIC.md)

原 0.45 m 档的 20 项完整配对中，10 项至少一次实际被雷达观测到移动圆柱、2 项接触圆柱，另有 4 项工程缺测。5.204 m 的扇区 5 样例由静态安全到达转为动态无接触超时，已有短距退化证据。相同模型上的小幅档即使改善，也只表明该固定任务集对这一预定扰动的敏感性。文献中的跨场运动、多人交互、新起终点和不同运动波形需要各自的覆盖证据。本笔记只做文献、源码和既有结果核对。 [T502 静动配对结果](DYNAMIC_T502_RESULTS.md)
