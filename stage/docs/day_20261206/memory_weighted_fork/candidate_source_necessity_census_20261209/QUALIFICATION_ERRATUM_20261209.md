# 候选资格清单勘误

原始候选清单保留不变。本勘误把东北固定转向根的已归档零步失败补入资格状态，供后续筛查读取。

原清单把 `train_northeast_cluster_east_to_north` 记为只有静态证据，原因是清单生成时没有关联零步目录。归档的零步读回已经给出完整结论。主算和冷审各完成一次零步初始化，48 束首包和积分通过，实测车体局部半宽为 `0.305000441 m`，超过静态模板半宽 `0.25 m`，因此车体模板门失败。该根在零步关闭，未获得端点资格。

修正后的机器状态为 `closed_zero_step_failure_body_template`。它不进入第二异终局分母，也不应再次启动零步或端点。

| 项目 | 值 |
| --- | --- |
| 根 | `train_northeast_cluster_east_to_north` |
| 静态证书 | `northeast_cluster_full_clearance` |
| 零步读回 | `northeast_cluster_zero_step_readback` |
| 零步结果 | 车体模板门失败 |
| 端点资格 | 未开始 |
| 第二异终局资格 | 否 |
| 修正后合格异终局 | `1/2` |
| 修正后同前缀配对 | `0` |

证据哈希如下，原件保持可复核。

- 原候选清单 `CANDIDATE_CENSUS.json` SHA-256 `8d23849d2deee5eb0185161c686814e080e49a3c400c39222c18d908c69a1067`
- 零步读回 `FINDINGS.md` SHA-256 `982700119db5e91e7154d93c61b40978131045c349a1aa211965ae9498e367e7`
- 零步读回 `EXECUTION.json` SHA-256 `72e221b4e5af0e7e2d39a12a0c3895d83c2dc95fb887b0198352ab9d0a633d64`

本勘误没有启动模拟器、原生回合、物理步、策略前向、采样、学习或验收。
