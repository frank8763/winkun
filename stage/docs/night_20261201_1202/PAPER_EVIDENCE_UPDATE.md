# 12 月 1 日论文证据更新

## 论文主线

现在最可检验的主张是，在端到端循环导航中，用同历史干预的闭环后果筛选旧任务约束，再把约束用于新任务 PPO 更新后的策略修正。论文评价应同时统计旧成功变失败、旧能力救回和新任务安全到达，并按更新批次报告。动作误差与训练代理收益可帮助定位机制，闭环终态决定效果。当前数据支持一次局部救回，仍需复验修正规则是否能跨更新批次和场景减少遗忘。

| 证据 | 已观察到的结果 | 稿件中的定位 |
|---|---|---|
| T792 同一新批次，W′ 与 D′ | W′ 丢失 1/2 旧任务，首失例完整记录逐字节复现。D′ 保持 2/2，新任务两组均 2/2 | 同一保存 W′ 出发的条件修正有一次救回。四个验收点已曝光 |
| 构造外旧起点 | W′、D′ 都安全到达，新任务 2/2 来自已核档案 | 两组均保持。该点未提供两组间的抗遗忘差异 |
| 独立的第三批更新 | W 首项安全，按预定规则终止，D 未执行 | 有一批通过首项门。其余旧点和 D 缺测 |
| 固定全场地 | W′、D′ 同样 7/24 且成功集合一致。两者远档均 0/8 | 固定场景的能力上限。22 个起点为新闭环，另两个复用已核配对 |
| 远档同历史机制消融 | sector5 两个转向分支均撞原障碍。sector2 持续驱动两支均撞同一圆障，单段驱动两支均超时，四支均未到达 | 已暴露开发点的负结果。用于说明机械加速或单个转向改动无法在这些条件下解决远档导航 |

[局部救回与审计](../day_20261201/t792/fixed_batch_gate/RESULTS.md) · [构造外旧点](../day_20261201/t792/independent_prime_pair/RESULTS.md) · [第三批](../day_20261201/t792/third_batch/RESULTS.md) · [全场地](paired_panel/RESULTS.md) · [转向分叉](far_steering_fork/RESULTS.md) · [驱动与转向消融](drive_steer_2x2/RESULTS.md)

## 可并入 Results 的英文工作段

> On a fixed shared PPO batch, the outcome-weighted replay policy W′ lost one of two previously successful navigation tasks. Its first failure reproduced byte-for-byte. The outcome-constrained candidate D′, constructed from the saved W′ checkpoint, recovered that task and retained both new tasks. Both policies reached the goal on the additional development start excluded from candidate construction. On the fixed 24-start field panel, both policies reached the same seven goals and neither reached any of the eight far goals. In a matched-history intervention at one far start, sustained full drive led to contact with the same obstacle under both steering conditions. A one-hold drive pulse avoided contact but exhausted the original time limit in both conditions.

审计随结果单列。W′ 的原 Actor 更新逐位复算失败，末参数最大绝对差约 (1.39\times10^{-17})。随后用保存的 W′ 精确重建 D′，完整核验了 13 条闭环记录。第三批采用事先设定的独立反向数值容差和保存梯度的逐步重放，两条审计口径按原记录报告。不能用后续审计覆盖原结果的差异。[更新差异及来源诊断](../day_20261201/t792/fixed_batch_gate/ACTOR_AUDIT_FINDINGS.md)

## 下一轮首先检验什么

优先检验旧任务约束中的**闭环后果标签是否提供独立价值**。固定相同的起始模型、预先锁定的多批新任务交互、PPO 更新预算和旧回放样本，至少比较均匀回放、后果加权回放，以及在同一加权模型上加入闭环后果约束。再用同范数、同参数范围但不使用后果方向的修正控制修正量。先冻结各臂及批次，再测未用于选方向或调门槛的旧起点和同一组新任务。逐批报告两组原本都成功、同时失败、修正救回和修正额外丢失。遇到基线没有遗忘的批次仍保留其验收结果，避免只把有机会救回的批次写成总体结论。主要指标是配对的旧任务额外失败与新任务安全到达。场景与更新批次是复验单位，同一回合的连续决策和逐位重生记录不能充当独立样本。

远档消融留在机制章。四个分支共享同一历史和同一首段执行；它们在持续驱动条件下出现同障碍碰撞，在单段干预条件下出现超时。这一节用于解释为什么把驱动、转向或距离差直接作为保持标签会误判。后续若利用远档数据训练，需要先找到在真实历史上产生安全到达的分支，再独立验证冻结后的自主策略和旧任务保持。留出验收仍保持封存。本工作段与对照设计未启动新的原生或训练。
