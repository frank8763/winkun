# T817 夜间三臂最终交接

北京时间 2026-12-06T09:15:45+08:00 完成退出核验。23 个登记服务的主 PID 均为 0，各匹配的服务进程组均已清空。防休眠服务按原定时间自动退出。

## 结果与支出

- 固定三条训练种子序列共九块，缺测 0。共 165 次原生、3,820,121 物理步、210 条命令。主算和冷审每角色分别执行 108 次 Actor Adam 与 288 次 Value Adam 尝试。U/K/C 接受 Actor 步分别为 36/3/29。
- U 在三条序列全程保住两项旧任务。K 在第一序列丢一项后未恢复，C 在第一序列丢一项后恢复。U 和 C 分别在不同序列中各一次到达新起点，末块均未保持。三条种子序列共享同一个开发场地。
- KL 零物理复核找到满足原验收门的可行点。216 项裁剪前后峰值门逐项同判。覆盖审计中，碰撞检查点在成功历史上的命令差未过 0.0002，恢复检查点有 12 行转向差过界。实际轨迹在第 100 步采样已分歧，档案未锁定可归因的命令窗。
- 九块各角色模型用时主算 2939.414 秒、冷审 186.305 秒。额外四项成功的零物理预检与诊断合计主算 25.626 秒、冷审 25.653 秒。首次入口、隔离拒绝和扫描中断的失败日志单独保留，耗时未并入成功模型用时。完整上传与读回累计 237.227 秒。
- 14 份备份回执对应 1,239 件原件，共 139,778,444 字节。逐成员 SHA 和恢复索引完整读回通过，原件全部保留。

## 服务退出核验

| Stage 服务 | 终态 | 主 PID |
|---|---|---:|
| stage-t817-three-arm-coverage-audit.service | inactive | 0 |
| stage-t817-three-arm-coverage-driver.service | inactive | 0 |
| stage-t817-three-arm-keep-awake.service | inactive | 0 |
| stage-t817-three-arm-kl-numerics.service | inactive | 0 |
| stage-t817-three-arm-night-driver.service | inactive | 0 |
| stage-t817-three-arm-peak-driver.service | failed | 0 |
| stage-t817-three-arm-peak-gate-audit.service | failed | 0 |
| stage-t817-three-arm-peak-gate-isolation-recovery.service | inactive | 0 |
| stage-t817-three-arm-peak-recovery-driver.service | inactive | 0 |
| stage-t817-three-arm-post-cohort.service | inactive | 0 |
| stage-t817-three-arm-preflight-backup.service | inactive | 0 |
| stage-t817-three-arm-preflight-entry-repair.service | failed | 0 |
| stage-t817-three-arm-preflight-ready.service | inactive | 0 |
| stage-t817-three-arm-preflight.service | failed | 0 |
| stage-t817-three-arm-s1-b1.service | inactive | 0 |
| stage-t817-three-arm-s1-b2.service | inactive | 0 |
| stage-t817-three-arm-s1-b3.service | inactive | 0 |
| stage-t817-three-arm-s2-b1.service | inactive | 0 |
| stage-t817-three-arm-s2-b2.service | inactive | 0 |
| stage-t817-three-arm-s2-b3.service | inactive | 0 |
| stage-t817-three-arm-s3-b1.service | inactive | 0 |
| stage-t817-three-arm-s3-b2.service | inactive | 0 |
| stage-t817-three-arm-s3-b3.service | inactive | 0 |

失败态为已保存的入口或隔离中断，后续实际恢复另有冷审及备份回执。

[三臂结果与成本](COHORT_INTERPRETATION.md) · [存档诊断](ARCHIVED_FOLLOWUP_RESULTS.md) · [全部备份计数](READY_FOR_HANDOFF.json)
