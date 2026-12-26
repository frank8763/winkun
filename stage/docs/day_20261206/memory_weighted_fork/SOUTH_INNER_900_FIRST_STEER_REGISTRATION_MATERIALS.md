# 南内带第 900 步首令复验登记材料

**已按登记完成，主算、冷审和全原件远端读回通过。** [正式登记](south_inner_900_first_steer/AUTHORIZATION.json) · [结果](south_inner_900_first_steer/FINDINGS.md) · [读回](south_inner_900_first_steer/BACKUP_READBACK_RECEIPT.json)

本块检验在南内带两条原历史上，各自保留原起态和冻结末模型，仅把第 900 步后首个持有的转向改为同一模型在已归档交叉续行中发出的值，是否足以改变原到达类别。固定训练根 `train_south_inner_west_right_post_left_terminal_wall_open_right`、重置种子 `202612099918`、目标 `(-3.75, -3.25)`，沿用原场景、原 48 束、局部观测、连续 `drive/steer` 和单一执行出口。完整状态与动作 SHA-256 按原草案引用。 [预注册草案](SOUTH_INNER_900_FIRST_STEER_PREREG_DRAFT.md) · [训练根](south_inner_terminal_wall_static/ROOT.json)

| 固定顺序 | 原历史和冻结模型 | 第 900 步快照与替换转向来源 | 决策 9 的转向变更 | 原终局 |
|---|---|---|---|---|
| 1 | `main/eval_south_prefix`、`main/batch_2.pt` | 交叉臂 2 的 `fork.npz`、交叉臂 1 的 `commands.npz` | `-0.17555423080921173 → -0.1753244251012802` | 20,939 步碰撞 |
| 2 | `audit/eval_south_prefix`、`audit/batch_2.pt` | 交叉臂 1 的 `fork.npz`、交叉臂 2 的 `commands.npz` | `-0.17485672235488892 → -0.17508651316165924` | 11,194 步安全到达 |

两臂 `drive` 均为 `1.0`。锁原命令及替换命令的 `float32` 字节。重放实际历史至第 900 步，逐位核 203 元素积分、120 维首包、实际历史、读包前后循环状态、原首令及替换命令。决策 9 持有覆盖物理步 901–1,000，在首次原生终止或合同截停处停止。完成第 1,000 步且仍可续行时，决策 10 从原模型接续的循环状态读取实际观测、实际替换命令和持有计数，自第 1,001 个物理步执行自主指令。 [原回合结果](south_inner_3600_curriculum_ppo/FINDINGS.md) · [交叉续行结果](south_inner_900_crossover/FINDINGS.md)

## 凭据与预算

| 凭据 | 核对结果 |
|---|---|
| 预注册草案 | SHA-256 `3f276e99f48d20af729f3dd5561794cc17a9247aff0ee5353d2b73a3a0ceffaf` |
| 本复验离线零步凭据 | `ZERO_PHYSICS_FIRST_STEER_PREFLIGHT_PASS`，SHA-256 `a8b874de39e25169c655b80fd0c684f0af4c905ad99ab53da0405ab0543210f7`，绑定上表草案及两份索引 |
| 原回合归档 | 257 件及索引已远端读回，索引 SHA-256 `49b0494aee2b16b1ba60aace2c85f3c6c309f6a1dfff53956aa56d62154c1e66` |
| 交叉续行归档 | 43 件及索引已远端读回，索引 SHA-256 `00f9e6cf3bbde54382565e46e19f482fd7bc8d7fbf3f27de63beb4d1b2e1a83b` |
| 交叉块原生依赖锁 | 既有 383 项指纹可作为新锁底稿，旧锁 SHA-256 `40e5513f3b6878e1c5044266c62941e0eafa10b9402dc4cba1e55954b5d71eda` |

离线凭据已复算两臂决策 9 的循环状态与命令字节，并用两次各 100 步的模拟持有核对决策 10 接收实际替换命令、持有计数 100 和继承的循环状态。前 117 维观测取自归档样本。原生初始化、物理步和优化器更新均为零。决策 10 的完整实况首包和模型输出须由将来的原生轨迹给出。 [离线零步凭据](../../../runs/t817_direction_control/memory_weighted_fork/south_inner_900_first_steer_offline_preflight/PREFLIGHT.json) · [原回合读回](south_inner_3600_curriculum_ppo/BACKUP_READBACK_RECEIPT.json) · [原回合索引](south_inner_3600_curriculum_ppo/RESTORE_INDEX.json) · [交叉块读回](south_inner_900_crossover/BACKUP_READBACK_RECEIPT.json) · [交叉块索引](south_inner_900_crossover/RESTORE_INDEX.json) · [交叉块旧锁](south_inner_900_crossover/NATIVE_INPUT_LOCK.json)

**每臂各一次，最多 34,697 物理步。** 每臂预算由 900 步复原、最多 100 步干预和最多 33,697 步自主续行组成。两臂合计最多 69,394 步、两次原生初始化尝试，末持有最多 97 步。提早终止、失败和中断均按实际耗步计入。主判据为原生到达标记和原 0.20 米到达圈均满足，全程无碰撞、越界或姿态超域。碰撞、超时、场界或姿态截停及行政缺测分列。两臂完整且臂 1 到达、臂 2 非到达才支持固定干预的双向翻转。单臂翻转只支持相应原历史，截停或缺测时配对判读待定。按原草案保留各距离带偏角、90° 对正失效、最近距离及退离诊断。 [判定合同](SOUTH_INNER_900_FIRST_STEER_PREREG_DRAFT.md#终局判读与预算)

## 专用入口与零物理步验证

- 第 900 步用原生重置后的逐持有重放复原完整积分，和该臂归档的 203 元素积分、首包、历史及循环状态逐位比对。决策 9 的原提案与实际替换命令分别归档，两项检查通过才下发替换转向。第 1,000 步核对实况首包、实际前命令、持有计数、时钟与继承的循环状态，通过才由同一冻结末模型发出决策 10。冷审独立复算原提案和后续自主命令，核对已执行的替换、终局及逐步账本。 [专用原生入口](../../../experiments/t817_direction_control/memory_weighted_south_inner_900_first_steer.py) · [冷审](../../../experiments/t817_direction_control/memory_weighted_south_inner_900_first_steer_audit.py)
- 两臂以归档第 900 步积分和冻结模型进入实际发令代码。后续步进被截获，决策 10 的前 117 维取自归档样本，前命令及持有计数由实际持有循环构造。正常交回 2/2，发令负例 32/32 在对应关口停发，其中第 900 步 14 项、第 1,000 步 18 项。两臂模拟的持有第 37 步终止均只计 37 步干预并停止交回。冷审还拒绝 8 项篡改，97 步末持有核验通过。原生初始化、物理步和优化器更新均为零。CPU14 单线程，8 GiB、零 Swap，连续 SMT 隔离 30.047 秒。 [验证代码](../../../experiments/t817_direction_control/memory_weighted_south_inner_900_first_steer_check.py) · [入口零步凭据](../../../runs/t817_direction_control/memory_weighted_fork/south_inner_900_first_steer_native_preflight/NATIVE_ENTRY_VERIFICATION.json)
- 398 项依赖凭据已锁定，沿用前块 383 项指纹并加入新入口、冷审、零步检查、草案及所需归档证据。新锁 SHA-256 为 `8b4e83dfbcbb2299e2f89b4fb8da27e170fc796211a0b3f1aa75edbe1b31117b`，零步凭据 SHA-256 为 `02004b34319e9e2a990f34386230e8a11c9ad1071765a7be80d43a9279b8b27c`。入口验证了正式登记及单独启动授权缺失时均拒绝启动。 [依赖锁](../../../runs/t817_direction_control/memory_weighted_fork/south_inner_900_first_steer_native_preflight/NATIVE_INPUT_LOCK.json)

## 已采用的启动与结案条件

正式登记已绑定依赖锁、两道停发凭据及新块服务身份。取得单独启动授权后，先核登记和凭据指纹，再现场核无重复服务与 PID/startticks，再按主算 CPU14、冷审 CPU15 各单核单线程、CPU-only、连续 30 秒 SMT 隔离、8 GiB、零 Swap 准入。准入／单角色／计算总限 120／370／520 秒，按较早截止。新增文件和归档 18 MiB、单件 8 MiB、Stage 守卫 9.95 GiB、预留 128 MiB、空闲至少 40 GiB。独审及全原件和索引远端读回后结案，传输准入／传输 40／150 秒，最多一次传输恢复。 [既有资源合同](SOUTH_INNER_900_CROSSOVER_PREREG_DRAFT.md#硬预算与收尾)

登记文件 SHA-256 为 `8e8707811a7aeadcf6b0721ae2024095b9120af01cbf5ed9c35122e9454652d3`。启动与传输服务均已核验退出。 [启动记录](south_inner_900_first_steer/LAUNCH.json) · [执行记录](south_inner_900_first_steer/EXECUTION.json)
