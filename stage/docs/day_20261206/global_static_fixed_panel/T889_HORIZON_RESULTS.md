# T889 等步数对照｜40 秒截断与连续采样

两组都从 T786 出发，用相同的正常开发起点、分槽噪声种子和 PPO 参数训练。只改变长距回合在 40 秒处是否强制重置。每组 415,064 个静态物理步、8 次策略和 32 次价值更新。冻结末模型后，每组从全场原起点跑 24 对静态、动态任务。

## 全场验收

每个距离固定 8 项，格内依次为安全到达／碰撞／超时。保留按同环境、同任务的 T786 成功集合逐个核验。

| 环境 | 模型 | 5.204 米 | 9.617 米 | 12.565 米 | 总到达 | 原成功保留 | 越界／缺测 |
|---|---|---|---|---|---:|---:|---:|
| 静态 | 冻结 T786 | 5／0／3 | 2／4／2 | 0／6／2 | 7/24 | 7/7 | 0／0 |
| 静态 | 40 秒截断 | 5／0／3 | 2／4／2 | 0／6／2 | 7/24 | 7/7 | 0／0 |
| 静态 | 连续采样 | 5／0／3 | 3／4／1 | 0／6／2 | 8/24 | 7/7 | 0／0 |
| 动态 | 冻结 T786 | 5／0／3 | 3／4／1 | 0／6／2 | 8/24 | 8/8 | 0／0 |
| 动态 | 40 秒截断 | 5／0／3 | 2／4／2 | 0／6／2 | 7/24 | 7/8 | 0／0 |
| 动态 | 连续采样 | 5／0／3 | 3／4／1 | 0／6／2 | 8/24 | 7/8 | 0／0 |

![全场逐项终局](../../../runs/t817_direction_control/t889_horizon_report/PANEL.png)

通过条件为两种环境各至少一次长距安全到达，保住各自 T786 的全部成功，且各自总碰撞数不增加。

**40 秒截断未通过联合门槛。** 静态相对 T786 新增 无，丢失 无。 动态相对 T786 新增 无，丢失 9.617 米扇区 7。

**连续采样未通过联合门槛。** 静态相对 T786 新增 9.617 米扇区 0，丢失 无。 动态相对 T786 新增 9.617 米扇区 0，丢失 9.617 米扇区 7。

连续组相对截断组的到达变化如下。

- 静态新增 9.617 米扇区 0，丢失 无。全部终局发生变化的任务共 1 项。
- 动态新增 9.617 米扇区 0，丢失 无。全部终局发生变化的任务共 1 项。

## 9.617 米扇区 0 的新增到达

截断组与连续组首次进入距目标 1 米时，车头与目标方向的绝对夹角分别为 51.4°、10.8°。截断组最近仅到 0.607 米，随后远离目标并超时。连续组在第 38,299 步（76.598 秒）进入 0.20 米半径。该任务两组均未在决策雷达中命中移动柱，各自静动原生位姿与终止标志完全一致。它支持同任务末段对正改善，不能作为应对移动柱的独立成功证据。

## 9.617 米扇区 7 的保留情况

T786 在这个任务静态超时、动态到达。T887 静态曾到达，动态超时。下表给出本轮从正常起点出发的原生读数。

| 环境 | 模型 | 终局 | 最近目标距离（米） | 最近时刻（秒） | 首次进入半米的目标偏角 | 移动柱命中决策数 |
|---|---|---|---:|---:|---:|---:|
| 静态 | 40 秒截断 | 超时 | 0.300084 | 77.932 | 46.2° | 0 |
| 静态 | 连续采样 | 超时 | 0.278107 | 78.224 | 42.9° | 0 |
| 动态 | 40 秒截断 | 超时 | 0.279984 | 78.128 | 43.4° | 21 |
| 动态 | 连续采样 | 超时 | 0.253401 | 78.312 | 39.3° | 20 |

## 12.565 米的八个扇区

每个箭头左侧为截断组，右侧为连续组。终距是终止时车体参考点到目标的距离。

| 扇区 | 静态终局 | 动态终局 | 静态终距（米） | 动态终距（米） | 动态命中决策数 | 连续组静／动接触物 |
|---:|---|---|---:|---:|---:|---|
| 0 | 碰撞 → 碰撞 | 碰撞 → 碰撞 | 9.012 → 9.013 | 9.012 → 9.013 | 0 → 0 | 圆柱 7／圆柱 7 |
| 1 | 碰撞 → 碰撞 | 碰撞 → 碰撞 | 7.994 → 7.991 | 7.994 → 7.991 | 0 → 0 | 矩形 0／矩形 0 |
| 2 | 超时 → 超时 | 超时 → 超时 | 7.227 → 7.225 | 7.227 → 7.225 | 0 → 0 | 无／无 |
| 3 | 碰撞 → 碰撞 | 碰撞 → 碰撞 | 10.180 → 10.179 | 10.180 → 10.179 | 0 → 0 | 矩形 6／矩形 6 |
| 4 | 超时 → 超时 | 超时 → 超时 | 6.839 → 6.848 | 6.839 → 6.848 | 0 → 0 | 无／无 |
| 5 | 碰撞 → 碰撞 | 碰撞 → 碰撞 | 11.092 → 11.091 | 11.092 → 11.091 | 0 → 0 | 矩形 8／矩形 8 |
| 6 | 碰撞 → 碰撞 | 碰撞 → 碰撞 | 7.903 → 7.906 | 9.015 → 9.126 | 403 → 401 | 矩形 9／圆柱 9 |
| 7 | 碰撞 → 碰撞 | 碰撞 → 碰撞 | 12.294 → 12.294 | 12.294 → 12.294 | 0 → 0 | 矩形 7／矩形 7 |

- 40 秒截断的动态全场有 10/24 项雷达命中移动柱，2 项与它接触。长距分别为 1/8 和 1/8，长距静动逐步位姿及标志完全相同的有 7/8 项。静态长距发生 3 次固定墙端碰撞。
- 连续采样的动态全场有 10/24 项雷达命中移动柱，2 项与它接触。长距分别为 1/8 和 1/8，长距静动逐步位姿及标志完全相同的有 7/8 项。静态长距发生 3 次固定墙端碰撞。

![长距接触位置与余距](../../../runs/t817_direction_control/t889_horizon_report/LONG_DIAGNOSIS.png)

## 连续采样改变了哪些训练经历

| 采样 | 长距片段 | 到达 | 碰撞 | 超时 | 截断 | 每回合超过 40 秒的合计步数 | 全部训练决策数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 40 秒截断 | 20 | 0 | 0 | 0 | 20 | 0 | 4,154 |
| 连续采样 | 10 | 0 | 6 | 2 | 2 | 164,590 | 4,158 |

第一批两条长距轨迹前 20,000 步的观测、动作、位姿及原生记录逐位相同，南北槽也匹配。两批都按实际物理步配平，部分末动作不足 100 步，因而决策条数略有不同。后续采样从各自更新后的策略出发。

**起点差异。** 右侧训练起点沿 x 方向平移了 0.35 米，初始最短雷达读数为 0.590 米，6 次碰撞都发生在 49.786 至 56.654 秒，接触固定 3 号矩形。连续组在扇区 7 原起点的初始读数为 0.281 米，2.964 秒时碰到 7 号矩形。两处面对的障碍和失败时机均不同。雷达量距与整车净空含义不同。

**延迟反馈。** 按本轮 GAE 递推，单独考察这 6 次碰撞终罚，在第 40 秒那条决策的未归一化优势中，终罚的直接权重仅为 0.93% 至 6.70%。这里按 (0.995 × 0.95) 的实际间隔次幂计算，未计价值估计、策略参数共享及优势标准化的间接影响。该量只解释时间衰减，无法单独确定失败原因。

**净推进。** 在 167.532 秒内从 12.565 米进入 0.20 米半径，至少需要平均净接近 7.38 厘米／秒。

- 静态扇区 2 的截断组和连续组分别为 3.19、3.19 厘米／秒。
- 静态扇区 4 的截断组和连续组分别为 3.42、3.41 厘米／秒。

## 可复核范围

每组只有一条配对训练流。长距训练用偏移起点，T786 历史训练曾使用部分相关任务。结果可用于这批固定任务的回归比较，尚不能证明跨种子稳定性或新场景泛化。动态采用原单周期减幅合同，移动圆柱周期 12 秒，预先固定的一周期振幅为 0.25 米，其余周期为 0.45 米。

合计训练 830,128 步，验收 3,193,509 步，总计 4,023,637 步。两组各 24 对静动任务全部独审。连续组第一批采完后，第一次独审因迁核退出，保留原始中断记录。独立恢复从原件重建命令、优化器和模型，新增物理步为 0。训练与测试的本地原件和索引已逐件核验 SHA-256，远端读回待补。相关服务及登记 PID 和 startticks 均已退出。

[预注册协议](T889_HORIZON_PROTOCOL.md) · [原中断记录](../../../runs/t817_direction_control/memory_weighted_fork/t889_continuous_b1/PROGRESS.json) · [恢复独审](../../../runs/t817_direction_control/memory_weighted_fork/t889_continuous_b1_cold/AUDIT.json) · [逐项原件及审计索引](../../../runs/t817_direction_control/t889_horizon_report/CHECKED_RESULTS.json) · [同环境动态基线](DYNAMIC_T502_WINDOW_RESULTS.md)

| 批次 | 物理步 | 独审 | 原件索引 |
|---|---:|---|---|
| t889_reset_b1 | 207,532 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t889_reset_b1/AUDIT.json) | [本地读回](../../../runs/t817_direction_control/memory_weighted_fork/t889_reset_b1/LOCAL_READBACK.json) |
| t889_continuous_b1 | 207,532 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t889_continuous_b1_cold/AUDIT.json) | [本地读回](../../../runs/t817_direction_control/memory_weighted_fork/t889_continuous_b1/LOCAL_READBACK.json) · [冷审读回](../../../runs/t817_direction_control/memory_weighted_fork/t889_continuous_b1_cold/LOCAL_READBACK.json) |
| t889_reset_b2 | 207,532 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t889_reset_b2/AUDIT.json) | [本地读回](../../../runs/t817_direction_control/memory_weighted_fork/t889_reset_b2/LOCAL_READBACK.json) |
| t889_continuous_b2 | 207,532 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t889_continuous_b2/AUDIT.json) | [本地读回](../../../runs/t817_direction_control/memory_weighted_fork/t889_continuous_b2/LOCAL_READBACK.json) |
| t889_reset_panel_00 | 52,192 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t889_reset_panel_00/AUDIT.json) | [本地读回](../../../runs/t817_direction_control/memory_weighted_fork/t889_reset_panel_00/LOCAL_READBACK.json) |
| t889_continuous_panel_00 | 53,442 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t889_continuous_panel_00/AUDIT.json) | [本地读回](../../../runs/t817_direction_control/memory_weighted_fork/t889_continuous_panel_00/LOCAL_READBACK.json) |
| t889_reset_panel_01 | 98,245 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t889_reset_panel_01/AUDIT.json) | [本地读回](../../../runs/t817_direction_control/memory_weighted_fork/t889_reset_panel_01/LOCAL_READBACK.json) |
| t889_continuous_panel_01 | 100,670 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t889_continuous_panel_01/AUDIT.json) | [本地读回](../../../runs/t817_direction_control/memory_weighted_fork/t889_continuous_panel_01/LOCAL_READBACK.json) |
| t889_reset_panel_02 | 127,284 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t889_reset_panel_02/AUDIT.json) | [本地读回](../../../runs/t817_direction_control/memory_weighted_fork/t889_reset_panel_02/LOCAL_READBACK.json) |
| t889_continuous_panel_02 | 127,024 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t889_continuous_panel_02/AUDIT.json) | [本地读回](../../../runs/t817_direction_control/memory_weighted_fork/t889_continuous_panel_02/LOCAL_READBACK.json) |
| t889_reset_panel_03 | 145,592 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t889_reset_panel_03/AUDIT.json) | [本地读回](../../../runs/t817_direction_control/memory_weighted_fork/t889_reset_panel_03/LOCAL_READBACK.json) |
| t889_continuous_panel_03 | 146,530 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t889_continuous_panel_03/AUDIT.json) | [本地读回](../../../runs/t817_direction_control/memory_weighted_fork/t889_continuous_panel_03/LOCAL_READBACK.json) |
| t889_reset_panel_04 | 203,772 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t889_reset_panel_04/AUDIT.json) | [本地读回](../../../runs/t817_direction_control/memory_weighted_fork/t889_reset_panel_04/LOCAL_READBACK.json) |
| t889_continuous_panel_04 | 204,798 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t889_continuous_panel_04/AUDIT.json) | [本地读回](../../../runs/t817_direction_control/memory_weighted_fork/t889_continuous_panel_04/LOCAL_READBACK.json) |
| t889_reset_panel_05 | 214,724 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t889_reset_panel_05/AUDIT.json) | [本地读回](../../../runs/t817_direction_control/memory_weighted_fork/t889_reset_panel_05/LOCAL_READBACK.json) |
| t889_continuous_panel_05 | 214,333 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t889_continuous_panel_05/AUDIT.json) | [本地读回](../../../runs/t817_direction_control/memory_weighted_fork/t889_continuous_panel_05/LOCAL_READBACK.json) |
| t889_reset_panel_06 | 313,331 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t889_reset_panel_06/AUDIT.json) | [本地读回](../../../runs/t817_direction_control/memory_weighted_fork/t889_reset_panel_06/LOCAL_READBACK.json) |
| t889_continuous_panel_06 | 264,996 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t889_continuous_panel_06/AUDIT.json) | [本地读回](../../../runs/t817_direction_control/memory_weighted_fork/t889_continuous_panel_06/LOCAL_READBACK.json) |
| t889_reset_panel_07 | 463,288 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t889_reset_panel_07/AUDIT.json) | [本地读回](../../../runs/t817_direction_control/memory_weighted_fork/t889_reset_panel_07/LOCAL_READBACK.json) |
| t889_continuous_panel_07 | 463,288 | [通过](../../../runs/t817_direction_control/memory_weighted_fork/t889_continuous_panel_07/AUDIT.json) | [本地读回](../../../runs/t817_direction_control/memory_weighted_fork/t889_continuous_panel_07/LOCAL_READBACK.json) |
