# T1091-R1 预检结果

日期为 2026-12-17。该实验块只执行修订协议允许的只读预检，没有风险头拟合、Q 代理拟合、Actor 更新、物理步、新布局、全场测试、相机或 Phase 操作。

## 总结

状态为 **NO-GO / PRE-FLIGHT ONLY**。

| 检查 | 结果 | 说明 |
|---|---|---|
| 来源和成员 SHA | PASS | 9 个封存补件逐成员清单已保存 |
| manifest 库存 | PASS | 3,008 个候选行，2,368 个 canonical 输入 |
| 去重 | PASS_WITH_ALIASES | 320 组 exact alias，共 640 个重复行 |
| 时间边界 | FAIL | 封存输入缺少逐行决策时间和可见帧时间 |
| 单位合同 | FAIL | 补件混合缩放特征、m、rad 和 mm，尚无逐字段目标映射 |
| 固定张量梯度 dry-run | PASS_EXECUTION_SHAPE_ONLY | 梯度有限且非零，优化器步数为 0 |
| 风险头拟合 | NOT RUN | 由于时间和单位合同失败而禁止 |
| Q 代理拟合 | NOT RUN | 由于时间和单位合同失败而禁止 |
| Actor 更新 | NOT RUN | 0 步 |

## 关键发现

- S7、S8 和 S9 的开发输入前 29 维逐行相同，共 192 行 alias。
- S7、S8 和 S9 的 T1071 输入逐行相同，共 64 行 alias。
- S7、S8 和 S9 的 T1073 输入逐行相同，共 64 行 alias。
- 三类重复合计 320 个 alias 组和 640 个重复行。它们只能保留一个 canonical row，不能跨分区计数。
- 固定张量 dry-run 的 Actor 梯度范数为 8.262842415652434，说明修订公式在形状上可微。该数字不是模型训练结果，也不证明 Q 代理或风险头已经存在。

## 收据

- [来源逐成员 manifest](../../../runs/t817_direction_control/t1091_r1_preflight/SOURCE_MANIFEST.json)
- [canonical manifest](../../../runs/t817_direction_control/t1091_r1_preflight/t1091_r1_manifest.jsonl)
- [库存计数](../../../runs/t817_direction_control/t1091_r1_preflight/MANIFEST_COUNTS.json)
- [重复 alias](../../../runs/t817_direction_control/t1091_r1_preflight/DUPLICATE_ALIASES.json)
- [冲突隔离](../../../runs/t817_direction_control/t1091_r1_preflight/CONFLICT_QUARANTINE.json)
- [未解析隔离](../../../runs/t817_direction_control/t1091_r1_preflight/UNRESOLVED_QUARANTINE.json)
- [分区合同](../../../runs/t817_direction_control/t1091_r1_preflight/SPLIT_MANIFEST.json)
- [时间边界](../../../runs/t817_direction_control/t1091_r1_preflight/TIME_BOUNDARY.json)
- [单位合同](../../../runs/t817_direction_control/t1091_r1_preflight/UNIT_CONTRACT.json)
- [标签合同](../../../runs/t817_direction_control/t1091_r1_preflight/LABEL_CONTRACT.json)
- [校准合同](../../../runs/t817_direction_control/t1091_r1_preflight/CALIBRATION_CONTRACT.json)
- [动作支持合同](../../../runs/t817_direction_control/t1091_r1_preflight/SUPPORT_CONTRACT.json)
- [梯度 dry-run](../../../runs/t817_direction_control/t1091_r1_preflight/PRELIGHT_GRADIENT.json)
- [总结果](../../../runs/t817_direction_control/t1091_r1_preflight/RESULT.json)
- [本地读回](../../../runs/t817_direction_control/t1091_r1_preflight/LOCAL_READBACK.json)
- [逐项 SHA-256](../../../runs/t817_direction_control/t1091_r1_preflight/SOURCE_AND_OUTPUT_SHA256.txt)

## 决定

预检结果没有授权任何参数更新。下一步只能补齐封存数据中的字段级决策时间、布局族和单位映射，再重新冷审。不得根据这次 dry-run 直接拟合风险头、拟合 Q 代理或训练 Actor。
