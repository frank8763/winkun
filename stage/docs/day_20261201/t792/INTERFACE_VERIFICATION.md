# T792 完整 Session 记录接口验收

本次只做零物理接口核验，不启动 T792 原生、不加载 `dev_task6_00`。目标是把实时 `Session` 与旧档案数组的边界一次性锁定，避免再次出现“闭环已经跑完但记录器在保存阶段丢失终态”的情况。

## 已锁定的真实字段

`Session.arrays()` 提供：`states`、`next_states`、`actions`、`native_counts`、`poses`、`next_poses`、`end_flags`、`rewards`、三组 history、`initial_native_integration`、`final_native_integration`、GRU hidden、随机 proposal 字段。实时 `Session` 自身提供：`owner`、`digests`、`goal`、`scene`、`initial`、`steps`、`cap`、`result()` 的终态字段和 `env`。

新的 `recording.capture()` 在任何语义断言之前读取并封存两者；`recording.persist()` 先写完整 pickle-free NPZ、flush、fsync，再执行 `record_audit.structure()`。失败也会保留捕获到的部分记录和异常元数据，不会覆盖或丢弃已经完成的物理步。

归档记录固定包含：终态 `complete/collision/success/timeout/administrative_censor/physics_steps/remaining_m/terminal_contacts`，逐 hold `poses/next_poses/native_counts/hold_sha256`，完整 `states/next_states`，`innovations/raw_actions/locations/actions`，GRU `hidden_before/last_hidden_after`，初末203维积分、目标、场景、seed、sigma、策略哈希、所有权和记录 schema。`record_audit.py` 不导入 recorder，独立重建命令、噪声、裁剪和 carry。

## 零物理验证结果

运行入口：

```text
./run_stage.sh stage/experiments/t792_paired_noise/test_record_interface.py
./run_stage.sh stage/experiments/t792_paired_noise/test_record_terminal_matrix.py
```

结果均 PASS：

- 真实 `Session.arrays()` 字段集合与 Session 实时 metadata 由 collector 读取；一个完整碰撞样例先持久化，再由独立进程复算命令、噪声和 GRU carry，`CAUSAL_COMMAND_NOISE_CARRY_PASS`。
- 独立终态矩阵逐字节读取 T669 原始记录，覆盖 COLLISION（seed0，13,771步）、SAFE_GOAL（seed1，18,879步）和 TIMEOUT（seed6，23,334步）；三种完整 schema 均通过独立结构、噪声、动作和 carry 审计。
- 物理步、原生回合、优化器、反向传播均为0；`dev_task6_00`未读取、未用于构造输入。

此前两条 T792 部分原件继续保留，不能把这次接口验收改写成科学结果。补跑仍须重新执行并保存完整终态。
