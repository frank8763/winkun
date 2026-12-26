# 第二异终局必要条件仍未满足

按已登记屏幕结果核账，三个不同训练根已通过静态全车、路线、身份和场界条件，另有一个东北固定转向根只完成静态复核。

机器可读清单记录两根的静态结果和端点结果 SHA，并将二者标记为 `closed_double_arrival`。 [机器清单](CANDIDATE_CENSUS.json)

| 候选根 | 静态通过格 | 已有端点终局 | 是否可作为新家族 |
| --- | ---: | --- | --- |
| 东侧外带左箱右柱 | 3 | T501 到达／T786 到达 | 否，已关闭双到达 |
| 西北内带东向左箱柱 | 4 | T501 到达／T786 到达 | 否，已关闭双到达 |
| 加宽东南短接近 | 1 个固定根 | T501 到达／T786 到达 | 否，已关闭双到达 |
| 东北固定转向 | 静态通过 | 未完成零步与端点 | 否，证据链未完成 |

东侧根为 train_east_outer_northbound_opposed_box_then_post，西北根为 train_northwest_inner_eastbound_same_side_box_post，加宽东南根为 train_wide_southeast_rect9_westbound。三者的端点原件、静态结果、身份和备份读回均已归档且为双到达。东北固定转向只有静态结果，没有零步和端点，不能进入资格分母。其余已核屏幕结果没有同时通过原障碍全车净空与连续路线门，或属于已登记的失败、越界和同终局根。候选静态格不构成新的训练家族。

本块未启动模拟器、原生初始化、物理步、策略前向、采样、学习或验收。必要条件失败保存，合格异终局家族仍为 1/2，同前缀终局配对仍为 0。 [东侧端点](../east_outer_northbound_opposed_box_then_post_endpoints/FINDINGS.md) · [西北端点](../northwest_inner_eastbound_same_side_box_post_endpoints/FINDINGS.md) · [端点核账](../stage_audit_census_20261209.md)
