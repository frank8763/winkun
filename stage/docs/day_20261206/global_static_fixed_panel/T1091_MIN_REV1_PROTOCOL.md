# T1091-R1 不确定性感知安全 Actor 最小修订协议

状态为**协议修订草案**。本文件只修订 T1091 的数据去重、时间边界、单位与校准、以及可微 Actor 目标。原始协议 `T1091_UNCERTAINTY_SAFE_ACTOR_PROTOCOL.md` 保持只读，不覆盖、不启动训练。

## 0. 本轮决定

- 当前状态：`NO-GO / PRE-FLIGHT ONLY`。
- 本轮不执行风险头拟合、Q 代理拟合、Actor 更新、物理采集、求解、新布局、全场测试或 Phase 操作。
- 只有第 6 节的无参数预检全部通过，且冷审重新批准后，才可考虑风险头训练。风险头通过独立开发门后，才可考虑 Actor 更新。
- 即使全部门槛通过，8 个新布局族和 64 个起点仍只能支持 pilot 或安全保持表述，不能单独支持二区泛化结论。

## 1. 固定数据来源与不可变 manifest

### 1.1 来源登记

只读使用 T1090 v4 封存补件 S1、S3、S4、S5、S6、S7、S8、S9。每个压缩包和每个成员文件登记以下字段：

```text
source_archive, archive_sha256, member_path, member_sha256,
schema_version, producer_experiment, parent_source, created_at
```

manifest 文件固定为 `t1091_r1_manifest.jsonl`，每行一个**规范化决策样本**。压缩包内的重复副本只保留一个 canonical row，其余记录写入 `aliases`，不能增加样本数。

### 1.2 规范化样本键

每行必须包含以下键：

```text
layout_family_id, mirror_id, speed_variant_id, start_id,
episode_id, decision_index, decision_time_s,
observation_hash, action_hash, label_hash, feature_version
```

规范化输入只包括决策时刻及此前的观测和行为动作。使用固定字段顺序、IEEE-754 明确序列化和 UTF-8 canonical JSON 计算：

```text
observation_hash = SHA256(canonical_json(past_lidar_vehicle_role_fields))
action_hash      = SHA256(canonical_json(action_at_decision))
label_hash       = SHA256(canonical_json(complete_future_labels))
row_hash         = SHA256(canonical_json(all_canonical_fields))
```

### 1.3 去重和冲突处理

1. `row_hash` 相同的记录合并为一个 canonical row。
2. `layout_family_id + mirror_id + speed_variant_id + start_id + decision_index` 相同的记录视为同一决策位置。任何来源包中的派生标签只能作为 alias，不能跨分区重复计数。
3. `observation_hash + action_hash` 相同但 `label_hash` 不同的记录进入 `CONFLICT_QUARANTINE`，从训练、校准、开发、留出全部排除，并在收据中报告数量和来源。
4. 同一 `layout_family_id` 的所有镜像、速度组合、重复起点、未来标签和派生运动标签必须整体进入同一分区。
5. 无法从来源元数据确定布局族或起点的记录进入 `UNRESOLVED_QUARANTINE`，不得人工按结果补标签。

预检必须输出 `manifest_counts.json`、`duplicate_aliases.json`、`conflict_quarantine.json`、`unresolved_quarantine.json` 和逐项 SHA-256。任何冲突或未解析记录被误纳入模型输入时，协议立即失效。

## 2. 分区合同

分区单位是 `layout_family_id`，禁止按轨迹行或时间步随机拆分。使用固定字符串 `T1091-R1-layout-split-v1` 对布局族键做 SHA-256，并按整数模 100 分配：

```text
00–59  TRAIN        60%
60–74  CALIBRATION  15%
75–84  DEVELOPMENT   10%
85–99  HOLDOUT       15%
```

`CALIBRATION` 只用于风险下界校准，不能用于风险头参数更新。`DEVELOPMENT` 只用于预注册门槛，不能调权重或阈值。`HOLDOUT` 只在风险头和 Actor 完全冻结后读一次。分区表在任何参数更新前写入 `split_manifest.json` 并散列。

若任一分区没有至少 8 个布局族，或去重后某个反转/同向子集为空，风险头只能作诊断，Actor 不得启动。空组报告 `NOT_ESTIMABLE`，不得视为通过。由于第 4.2 节的 95% 有限样本分位数要求 `ceil(0.95*(n+1)) <= n`，校准布局族必须至少有 20 个，否则风险下界为 `NOT_ESTIMABLE`，立即停止。

## 3. 字段级时间边界

### 3.1 输入可见范围

对每个决策索引 `t`，允许输入字段必须满足 `timestamp <= decision_time_s(t)`：

- 270° 激光历史帧及其缺测掩码。
- 车辆位姿、速度、加速度、轮速和上一拍行为动作。
- 当前时刻已经完成的轨迹关联和前/后角色索引。
- 当前行为动作 `a_t`，仅用于风险头的行为样本或配对反事实记录。

输入禁止包含未来激光、未来车辆状态、未来行人轨迹、终点标签、碰撞标签、超时标签、碰撞后的状态、全轨迹均值/方差、未来最小净空或由未来数据计算的归一化统计。

角色索引必须由当前时刻可用的跟踪字段给出。若角色只能由未来交会结果确定，该行进入时间泄漏隔离，不得使用。

### 3.2 标签和删失

固定预测窗口 `H_eval` 必须在 manifest 中写死，所有样本使用同一窗口定义。标签可以使用 `[t, t+H_eval]` 内的未来状态：

- `c_f_mm`、`c_r_mm`：前、后行人的最小净空，单位为 mm。
- `y_collision`：窗口内首次碰撞为 1。
- `event_time_s`：首次碰撞或首次低于 50 mm 的相对时间。
- `terminal_status`：到达、碰撞、越界、超时、缺测。

窗口未完整观测的超时、越界和缺测行是删失样本，不能当作安全负例。它们从完整净空回归和 Brier 计算中排除，但必须保留在闭环硬门统计中。碰撞标签的时间窗、删失编码和排除数量写入 `label_contract.json`。

## 4. 单位、风险头和独立下界校准

### 4.1 唯一内部单位

风险头唯一输出单位为 mm：

```text
mu_j_mm    = 50 mm * m_j
sigma_j_mm = 1 mm + 50 mm * softplus(u_j)
```

其中 `j ∈ {f,r}`。损失可使用无量纲残差

```text
z_j = (c_j_mm - mu_j_mm) / 50 mm
```

但模型输出、校准分数、下界和所有报告必须回到 mm。`50 mm` 只表示物理安全线和训练尺度，不自动表示 95% 覆盖。

### 4.2 Split-conformal 风险下界

风险头只在 `TRAIN` 拟合。完成后冻结参数，在独立 `CALIBRATION` 布局上计算每个布局族的联合分数：

```text
E_g = max over t,j of (mu_j_mm(t) - c_j_mm(t)) / sigma_j_mm(t)
```

对 `E_g` 的布局族集合取预注册有限样本分位数。令 `n` 为校准布局族数、`alpha=0.05`：

```text
k = ceil((n + 1) * (1 - alpha))
if k > n: q_95 = +infinity and STOP
else: q_95 = max(0, k-th order statistic of E_g)
L_j_mm(s,a) = mu_j_mm(s,a) - q_95 * sigma_j_mm(s,a)
```

`q_95` 在读 DEVELOPMENT 或 HOLDOUT 前冻结。不得用测试结果调整 `q_95`。报告同时给出按布局族聚类 bootstrap 的覆盖区间。若 `n_calibration_layouts < 20` 或 `k > n`，只报告诊断，不进入 Actor。

### 4.3 碰撞概率

`p_c` 固定表示同一 `H_eval` 窗口内的碰撞概率。Brier 分数只在窗口完整且非删失的样本上计算，超时、越界和缺测不编码成碰撞或安全。校准误差和 Brier 分数必须与冻结的标签合同一致。

## 5. 可微 Actor 目标

### 5.1 冻结动作价值代理

已存轨迹回报本身不能直接给 Actor 梯度。修订后先在 `TRAIN` 上拟合动作条件价值代理：

```text
Q_hat(h_t, a_t) -> normalized return-to-go G_t
```

`G_t` 是行为轨迹的 return-to-go 标签。`Q_hat` 参数在风险头训练前固定，不能使用 CALIBRATION、DEVELOPMENT、HOLDOUT 或独立布局。`Q_hat` 只作为可微离线代理，不等同于已经验证的环境 Q 函数。

### 5.2 Actor 输出和动作支持

Actor 仍是单一直接连续输出，记为 `a_phi(h)`。为避免未定义 KL，使用冻结基线动作的归一化平方锚定项，不把确定性向量距离称为 KL：

```text
d_support(a) = min_k ||a - a_k_train||_2
L_support    = ReLU(d_support(a) - d_max)^2
L_anchor     = ||a_phi(h) - a_0(h)||_2^2
```

`d_max` 在训练前由 TRAIN 动作支持的预注册 95% 邻近距离确定并冻结。任何 DEVELOPMENT 或 HOLDOUT 动作超过 `d_max` 时停止，不用新阈值补救。

### 5.3 可微损失

风险头和 `Q_hat` 参数均冻结后，Actor 使用一次固定配置：

```text
L_actor =
    - Q_hat(h, a_phi(h))
  + 10 * ReLU((50 mm - L_min(h,a_phi(h))) / 50 mm)^2
  + 5 * p_c(h,a_phi(h))
  + 0.10 * L_anchor
  + 0.10 * L_support
```

梯度通过 `Q_hat` 的动作输入和风险头的动作输入回传到 Actor，`Q_hat`、风险头和记忆编码器参数不更新。训练前必须确认 `∇_phi L_actor` 为有限且非零。若 Q 代理在 DEVELOPMENT 上不能通过预注册价值误差和动作排序门，Actor 不得启动。

### 5.4 Q 代理开发门

在参数冻结前登记：

1. DEVELOPMENT return-to-go RMSE 不高于 TRAIN-only 行为回归基线。
2. 同起点动作配对的 Q 排序方向正确率不低于 95%。
3. 95% 的 DEVELOPMENT Actor 输出落在 `d_max` 支持范围内。
4. 价值代理对动作输入的梯度有限、非零且无 NaN/Inf。

以上门槛任一失败时，只能报告风险读出，不能更新 Actor。

## 6. 预检顺序和硬停止

严格顺序如下：

1. 只读解包、来源 SHA、规范化、去重、冲突隔离。
2. 生成并散列 split、时间字段合同和单位合同。
3. 只读执行支持距离、标签完整性、单位转换和损失梯度 dry-run，参数和优化器步数必须保持 0。
4. 冷审预检收据全部通过后，才可单独登记风险头训练。
5. 风险头开发门通过后，另行登记 Q 代理和 Actor，不能合并启动。
6. 任一硬门失败，保留原件与失败收据，不改阈值、不换分区、不追加布局。

## 7. 必须保存的收据

```text
t1091_r1_manifest.jsonl
manifest_counts.json
duplicate_aliases.json
conflict_quarantine.json
unresolved_quarantine.json
split_manifest.json
label_contract.json
unit_contract.json
calibration_contract.json
support_contract.json
preflight_gradient.json
source_and_output_sha256.txt
```

本文件仅修订协议。没有任何风险头、Q 代理、Actor 或闭环结果可被提前写入论文。真实 Actor 更新、闭环收益和远端核验仍必须分别记录。
