# T852 原场景的独立训练种子压力验证

执行 T849 已写定的原场景部分。起始状态为 T845 核验的固定 T786 第四批末，保留原 Actor Adam 与 Value。六项 T792 输入的任务和初态逐项匹配 T786 原合同。前两项只供当前训练，后四项只验收。以实际登记场景 SHA 为准。该轮估计同场景的新训练随机实例，场景族复验仍须由单独资格验证。 [T849 预注册](../t849_t792_saved_recovery_provenance/REPLICATION_PREREGISTRATION.md) · [T845 前状态](../t845_t786_baseline_provenance/FINDINGS.md)

固定按 sector0、sector0、sector7、sector7 采集 ID 202612068510–202612068513 的四条在线样本。沿用 T846 的普通四步 PPO Actor Adam、固定 Value、样本顺序、行为密度核对与裁剪代理。一次保存重载后，以固定顺序各验收一次旧两项和新两项。若策略逐位不变则复用前状态，省去重复验收。四个验收终局都按到达、碰撞、越界、超时或缺测登记。 [T846 方法与冷审口径](../t846_t786_prospective_pressure/PROTOCOL.md) · [PPO 原始资料](../t846_t786_prospective_pressure/PRIMARY_REVIEW.md)

本轮门槛为更新前旧安全、更新后至少一项真实旧失例，且已具备的两个新项均安全。若门槛成立，再分别登记有限步、普通配对和响应加权对照，使用 T850 已核两根训练标签，验收终局只作主门和最终报告。若门槛失败或发生删失，保留本轮并按缺口另行准备。一次固定种子实例不估计种子总体的结果。 [T850 同策略配对](../t850_t786_two_response_families/FINDINGS.md) · [匹配响应主方案](../retention_next/PLAN.md)

至多 8 原生、313,680 步、18 条计费调用、4 次主算 Actor Adam。冷审用保存数据重新构造参数与 Adam，不新增原生。主算 360 秒，冷审 120 秒，科学外层 720 秒，逐成员备份及恢复索引读回 160 秒，新原件 16 MiB。CPU14 单线程 CPU-only、含 SMT 连续 30 秒隔离、8 GiB 零 Swap、原盘限额。四条已固定采样无替补。所有原始、失败和缺测保留。
