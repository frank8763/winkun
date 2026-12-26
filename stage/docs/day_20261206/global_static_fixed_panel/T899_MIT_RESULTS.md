# T899 MIT 公开双车场景迁移结果

T895 冻结策略仅在 Stage T502 原策略接口上运行。该轮使用作者仓库的 8 个双车预设，清空其余 T502 障碍，动态圆柱按对车直线运动。A 保留原几何，B 将几何等比放大到 12 米，C 为左右不对称近场扩展。source 保留作者对车偏好速度，scaled 将对车速度缩放到 Stage 标称 0.12 m/s 比例。每一格为一次运行，不能与论文表格直接排名。

| 组 | 对车速度 | 到达 | 碰撞 | 超时 | 越界 | 缺测 | 总步数 |
|---|---|---:|---:|---:|---:|---:|---:|
| A | source | 5 | 3 | 0 | 0 | 0 | 144,943 |
| A | scaled | 1 | 7 | 0 | 0 | 0 | 98,989 |
| B | source | 5 | 3 | 0 | 0 | 0 | 347,311 |
| B | scaled | 2 | 5 | 1 | 0 | 0 | 335,812 |
| C | source | 8 | 0 | 0 | 0 | 0 | 493,771 |
| C | scaled | 8 | 0 | 0 | 0 | 0 | 447,879 |

## 可比边界

论文报告的是全向机器人、周围行人状态输入和 500 个随机圆周场景。作者仓库的 8 项双车预设没有逐项论文成绩。本轮使用非全向 Stage 车辆、270° 48 束 6 米雷达和相对目标，属于场景迁移。不能据本表声称超过 CrowdNav、SARL 或 GA3C-CADRL。

## 逐项记录

| 任务 | 终局 | 对车命中雷达的决策包 | 首次命中步 | 最近中心距（米） | 首包中央量距（米） |
|---|---|---:|---:|---:|---:|
| A0_source | collision | 24 | 0 | 0.732 | 5.397 |
| A0_scaled | collision | 122 | 0 | 0.799 | 5.397 |
| A1_source | arrival | 141 | 0 | 1.666 | 4.849 |
| A1_scaled | collision | 117 | 0 | 0.588 | 4.849 |
| A2_source | arrival | 244 | 0 | 2.160 | 2.240 |
| A2_scaled | collision | 77 | 0 | 0.846 | 2.240 |
| A3_source | arrival | 289 | 0 | 2.623 | 3.423 |
| A3_scaled | collision | 113 | 0 | 0.901 | 3.423 |
| A4_source | collision | 23 | 0 | 0.839 | 4.185 |
| A4_scaled | collision | 112 | 0 | 0.786 | 4.185 |
| A5_source | arrival | 155 | 0 | 1.662 | 4.745 |
| A5_scaled | collision | 80 | 0 | 0.906 | 4.745 |
| A6_source | collision | 17 | 0 | 0.886 | 3.102 |
| A6_scaled | collision | 71 | 0 | 0.897 | 3.102 |
| A7_source | arrival | 281 | 0 | 0.964 | 1.125 |
| A7_scaled | arrival | 212 | 0 | 1.042 | 1.125 |
| B0_source | collision | 28 | 2500 | 0.731 | 6.000 |
| B0_scaled | collision | 147 | 13800 | 0.762 | 6.000 |
| B1_source | arrival | 339 | 2400 | 3.667 | 6.000 |
| B1_scaled | collision | 152 | 12400 | 0.796 | 6.000 |
| B2_source | arrival | 405 | 400 | 5.454 | 6.000 |
| B2_scaled | timeout | 780 | 2000 | 0.990 | 6.000 |
| B3_source | arrival | 293 | 1300 | 5.548 | 6.000 |
| B3_scaled | collision | 226 | 6100 | 1.004 | 6.000 |
| B4_source | collision | 34 | 3000 | 0.836 | 6.000 |
| B4_scaled | collision | 179 | 15300 | 0.722 | 6.000 |
| B5_source | arrival | 347 | 2300 | 3.666 | 6.000 |
| B5_scaled | arrival | 214 | 8700 | 1.854 | 6.000 |
| B6_source | collision | 32 | 2800 | 0.887 | 6.000 |
| B6_scaled | collision | 155 | 13800 | 0.819 | 6.000 |
| B7_source | arrival | 431 | 0 | 0.994 | 2.137 |
| B7_scaled | arrival | 365 | 0 | 1.160 | 2.137 |
| C0_source | arrival | 167 | 1100 | 1.025 | 6.000 |
| C0_scaled | arrival | 163 | 6100 | 0.934 | 6.000 |
| C1_source | arrival | 411 | 900 | 2.704 | 6.000 |
| C1_scaled | arrival | 320 | 4700 | 2.244 | 6.000 |
| C2_source | arrival | 541 | 0 | 2.328 | 5.294 |
| C2_scaled | arrival | 451 | 0 | 0.989 | 5.294 |
| C3_source | arrival | 593 | 0 | 3.491 | 5.583 |
| C3_scaled | arrival | 491 | 0 | 3.052 | 5.583 |
| C4_source | arrival | 175 | 1300 | 1.084 | 6.000 |
| C4_scaled | arrival | 193 | 6600 | 1.031 | 6.000 |
| C5_source | arrival | 418 | 900 | 2.726 | 6.000 |
| C5_scaled | arrival | 338 | 3400 | 2.839 | 6.000 |
| C6_source | arrival | 182 | 1200 | 1.120 | 6.000 |
| C6_scaled | arrival | 180 | 5800 | 1.040 | 6.000 |
| C7_source | arrival | 422 | 0 | 1.408 | 3.664 |
| C7_scaled | arrival | 363 | 0 | 1.503 | 3.664 |

本地逐件 SHA-256 读回通过，远端归档尚未读回。

## 结论

48 项共 1,868,705 个物理步，全部独立审计通过，本地逐件读回。A 组原速度到达 5/8，缩放对车到达 1/8。B 组到达 5/8 与 2/8。C 组到达 8/8 与 8/8。速度比例改变了相遇时序，不能解释成单纯算法强弱。

[协议](T899_MIT_PROTOCOL.md) · [文献核对](T899_PRIMARY_REVIEW.md) · [作者原始场景代码](T899_MIT_SOURCES/test_cases.py.txt)
