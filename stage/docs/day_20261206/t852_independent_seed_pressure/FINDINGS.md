# T852 独立训练种子的普通 PPO 更新保持两旧、两新

原场景的四次固定训练采样均安全到达。完成四次普通 PPO Actor Adam 后，重载同一更新后策略，旧 `dev_task6_21`、`hold_task6_06` 分别在 19,449、20,410 步安全到达，新 sector2、sector5 分别在 16,053、16,359 步安全到达。评估无碰撞、越界、超时或缺测。四次采样同属一个独立训练实例。该实例旧损失 0、新保持 2/2，因此未触发该训练实例的恢复对照。 [协议](PROTOCOL.md) · [原场景身份证据](../t851_zero_offset_scene_identity/FINDINGS.md)

累计 8 原生、189,691 步、18 调用。主算约 121.095 秒、冷审 4.745 秒，两者各另计连续隔离。独审重建同一更新和 Actor Adam，登记服务和各角色退出。37 件原件、4,248,221 字节与恢复索引完成全量远端读回。 [冷审执行](EXECUTION.json) · [备份回执](BACKUP_READBACK_RECEIPT.json)

接续 T853 只锁 T850 同一冻结 Actor 的两根训练配对，用于后续固定有限步资格。T852 验收数据不进入标签。 [T853 协议](../t853_t786_matched_response_manifest/PROTOCOL.md)
