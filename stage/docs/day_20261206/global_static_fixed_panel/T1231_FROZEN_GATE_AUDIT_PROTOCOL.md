# T1231 冻结候选训练前硬门独立审计

## 目的
对 T1230 的冻结参数融合候选做只读硬门审计。此块不训练、不更新 Actor 或 Critic，不运行物理闭环，不新增数据，不改风险、Q、动作支持阈值。

## 固定输入
本轮只读取以下已封存原件，预测与标签均沿用原件中已经封存的顺序。
- `stage/runs/t817_direction_control/t1225_t1091_r1_formal_reregistration/RESULT.json` SHA-256 `7d3051b117416f3bee06a996518ffe3aaf89383c46b8bd1aef857031b81e2ae0`
- `stage/runs/t817_direction_control/t1225_t1091_r1_formal_reregistration/FORMAL_REGISTRATION.json` SHA-256 `f50bea2fe9eaa97bf592a8fc29abf06f8fb67c0421ccacc86dd1aacd07abbf58`
- `stage/runs/t817_direction_control/t1098_readout/score/RESULT.json` SHA-256 `68bf4e4cdc7c9d5e42a83de49c3418684f90ac3e981b944bb8522897db688386`
- `stage/runs/t817_direction_control/t1098_readout/INDEPENDENT.json` SHA-256 `5c4f92fd11f53729d9f14d8847619202c6cab536a9027cfaf8dff131dda30efc`
- `stage/runs/t817_direction_control/t1098_readout/score/PAIRS.json` SHA-256 `ecd9abc134b1d4300ddb1edd4fb387447ba84ca2a5cb749a149a0ea79a148660`
- `stage/runs/t817_direction_control/t1098_readout/preflight/manifest_counts.json` SHA-256 `7c0c6da32b57f37a7106959c1498ce7608f70abcd86cca56b3dcd166368766d9`
- `stage/runs/t817_direction_control/t1229_paired_stress_risk/LABEL_SCORE_V2.json` SHA-256 `345b90b320f361723f7ab6d6b7e426f221366ecbb2eb41398c342a68b8a3af31`
- `stage/runs/t817_direction_control/t1230_frozen_prior_actor_fusion/RESULT.json` SHA-256 `ec502f8f3654297f8245e20b84279f75a9880430b626eaa2940258e475ecc699`
- `stage/runs/t817_direction_control/t1230_frozen_prior_actor_fusion/CORRECTION_READBACK.json` SHA-256 `024497153835641fa86922f3e0e33d0ddeada624ed8220626defd58104454852`

T1230 融合候选固定使用其封存结果。任何结果不得用于调节融合权重或选择模型。

## 独立复算项目和门槛
1. 时间/单位合同。复核 4,437 行的时间、单位、标签字段和冻结分区计数。保留 T1091 旧字段级时间来源缺失和旧目标字段映射缺失，不能把候选登记等同于原协议完全通过。
2. 风险校准。复核 Brier、ECE、覆盖率、删失和事件分母。正式门要求完整事件数至少 20，且原始配对可估计。T1229 的 2 个事件不得充当 20 个事件。
3. Q 排序。复核 972 对、正确数、95% 下限和最差族。门槛固定为 95%，最低正确数为 924。
4. 动作支持。复核行为动作 837 行中超出 `d_max=0.0618029965255788` 的数量，以及 Actor 自身支持结果。不得把 Actor 自身支持替代行为覆盖。
5. T1230 融合加载。仅检查融合哈希和训练计数，不读取新标签、不执行闭环。

MAIN 和 CHECK 以独立进程运行，同一科学摘要必须逐字段一致。任何门未过都只输出 NO-GO，不得启动 Actor。
