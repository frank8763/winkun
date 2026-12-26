# T502 静态和动态同批转向复验

复用原 T786 动静全场及重点组静态原件。新跑重点组动态 24 项、恢复原转向模型静态及动态各 24 项。每个条件均从原正常起点开始。候选沿用重点组驱动适配层，转向适配层换回 T786，零训练更新。

| 环境 | 冻结策略 | 5.204 米 | 9.617 米 | 12.565 米 | 越界／工程缺测 |
|---|---|---:|---:|---:|---:|
| 静态 | 冻结 T786 | 5／0／3 | 2／4／2 | 0／6／2 | 0／0 |
| 静态 | 重点采样 | 4／0／4 | 2／4／2 | 0／6／2 | 0／0 |
| 静态 | 恢复原转向 | 5／0／3 | 3／4／1 | 0／6／2 | 0／0 |
| 动态 | 冻结 T786 | 5／0／3 | 3／4／1 | 0／6／2 | 0／0 |
| 动态 | 重点采样 | 5／0／3 | 2／4／2 | 0／6／2 | 0／0 |
| 动态 | 恢复原转向 | 5／0／3 | 2／4／2 | 0／6／2 | 0／0 |

每个距离固定 8 项，表内依次为安全到达、碰撞、超时。转向复验的预登记联合标准未通过。

## 重点组短距退化的位置

静态扇区 5 从同一初态出发，普通和重点两组的执行命令在第 0 步分开，原生位姿从第 1 步分开，首个观测到的雷达差异在第 100 步。进入半米范围时航向与目标方向的夹角分别为 25.6°、28.5°。普通组在第 16,423 步到达。重点组在第 16,617 步最近，距目标 20.37 厘米，超出登记到达半径 3.70 毫米，此刻目标相对车头方位 94.2°。此后无碰撞超时，终距 2.580 米。

上轮等步训练中，普通组采到 6 次安全终局，重点组 2 次。重点组新增的开阔和墙端起点各两个采样段均在 20,000 步预算处截断。两组各有 1 次训练碰撞。这表明两组的成功终局反馈数量不同；只有一套配对训练随机流，尚不能由此确定训练退化的唯一成因。上轮采样对照使用普通 PPO，损失函数未引入安全乘子。

| 扇区 5 短距 | 环境 | 终局 | 最近距离（厘米） | 最近原生步 | 进入半米时目标偏角 |
|---|---|---|---:|---:|---:|
| 重点采样 | 静态 | 超时 | 20.370 | 16,617 | 28.5° |
| 恢复原转向 | 静态 | 到达 | 19.998 | 16,576 | 17.7° |
| 重点采样 | 动态 | 到达 | 20.000 | 16,385 | 27.0° |
| 恢复原转向 | 动态 | 到达 | 20.000 | 16,485 | 22.5° |

![扇区 5 两个场景首次接近目标的目标余距](../../../runs/t817_direction_control/t502_parallel_steering_report/SECTOR5_APPROACH.png)

## 按同一任务配对

| 扇区 | 距离（米） | 静态 T786／重点／恢复原转向 | 动态 T786／重点／恢复原转向 |
|---:|---:|---|---|
| 0 | 5.204 | 超时／超时／超时 | 超时／超时／超时 |
| 0 | 9.617 | 超时／超时／超时 | 超时／超时／超时 |
| 0 | 12.565 | 碰撞／碰撞／碰撞 | 碰撞／碰撞／碰撞 |
| 1 | 5.204 | 超时／超时／超时 | 超时／超时／超时 |
| 1 | 9.617 | 碰撞／碰撞／碰撞 | 碰撞／碰撞／碰撞 |
| 1 | 12.565 | 碰撞／碰撞／碰撞 | 碰撞／碰撞／碰撞 |
| 2 | 5.204 | 到达／到达／到达 | 到达／到达／到达 |
| 2 | 9.617 | 碰撞／碰撞／碰撞 | 碰撞／碰撞／碰撞 |
| 2 | 12.565 | 超时／超时／超时 | 超时／超时／超时 |
| 3 | 5.204 | 到达／到达／到达 | 到达／到达／到达 |
| 3 | 9.617 | 到达／到达／到达 | 到达／到达／到达 |
| 3 | 12.565 | 碰撞／碰撞／碰撞 | 碰撞／碰撞／碰撞 |
| 4 | 5.204 | 到达／到达／到达 | 到达／到达／到达 |
| 4 | 9.617 | 碰撞／碰撞／碰撞 | 碰撞／碰撞／碰撞 |
| 4 | 12.565 | 超时／超时／超时 | 超时／超时／超时 |
| 5 | 5.204 | 到达／超时／到达 | 到达／到达／到达 |
| 5 | 9.617 | 到达／到达／到达 | 到达／到达／到达 |
| 5 | 12.565 | 碰撞／碰撞／碰撞 | 碰撞／碰撞／碰撞 |
| 6 | 5.204 | 到达／到达／到达 | 到达／到达／到达 |
| 6 | 9.617 | 碰撞／碰撞／碰撞 | 碰撞／碰撞／碰撞 |
| 6 | 12.565 | 碰撞／碰撞／碰撞 | 碰撞／碰撞／碰撞 |
| 7 | 5.204 | 超时／超时／超时 | 超时／超时／超时 |
| 7 | 9.617 | 超时／超时／到达 | 到达／超时／超时 |
| 7 | 12.565 | 碰撞／碰撞／碰撞 | 碰撞／碰撞／碰撞 |

## 扇区 7 的中距静动分歧

恢复原转向模型在两个环境使用同一初态和权重。第 15,000 步，策略输入列 71, 83, 95（从零计）首次变化，同一步两个策略命令分开。车体位姿从第 15,001 步分开，当前帧 48 束雷达从第 15,100 步出现数值差异。动态回合中共有 20 次策略决策观测到移动柱。
进入半米范围时，静态的目标方位偏差为 21.5°，动态为 35.7°。静态第 38,222 步到达；动态第 38,803 步最近，剩 22.82 厘米，随后超时。

动态沿用逐项锁定的单周期 ±0.25 米、其余周期 ±0.45 米及原 12 秒周期。
冻结 T786有 10/24 项在执行策略的雷达观测中实际命中移动圆柱。
重点采样有 10/24 项在执行策略的雷达观测中实际命中移动圆柱。
恢复原转向有 10/24 项在执行策略的雷达观测中实际命中移动圆柱。

## 全表保留与变化

- 静态重点采样相对同环境 T786 保留原到达 6/7。新增到达 无。丢失到达 扇区 5、5.204 米。
- 静态恢复原转向相对同环境 T786 保留原到达 7/7。新增到达 扇区 7、9.617 米。丢失到达 无。
- 动态重点采样相对同环境 T786 保留原到达 7/8。新增到达 无。丢失到达 扇区 7、9.617 米。
- 动态恢复原转向相对同环境 T786 保留原到达 7/8。新增到达 无。丢失到达 扇区 7、9.617 米。

静态墙端碰撞按原固定矩形长短轴及距端面 0.50 米定义，重点组 5/24，恢复原转向组 5/24。

## 独审与原件

12 批合计 2,401,683 个新增物理步。各批独立重放完整命令，逐步核验终局、运动圆柱轨迹与命中束。首次入口在批名检查时停止；首次服务因几何模块导入路径缺失在放行前停止，正式尝试与物理步均为零。修正导入后按原物理预算执行。各批登记服务、PID 及启动时钟均已退出。已完成本地读回，远端读回待补。

| 批次 | 物理步 | 独审 | 本地原件索引 |
|---|---:|---|---|
| 1 | 215,892 | [记录](../../../runs/t817_direction_control/memory_weighted_fork/t502_parallel_steering_00_geometry/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t502_parallel_steering_00_geometry/LOCAL_READBACK.json) |
| 2 | 296,427 | [记录](../../../runs/t817_direction_control/memory_weighted_fork/t502_parallel_steering_01/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t502_parallel_steering_01/LOCAL_READBACK.json) |
| 3 | 191,443 | [记录](../../../runs/t817_direction_control/memory_weighted_fork/t502_parallel_steering_02/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t502_parallel_steering_02/LOCAL_READBACK.json) |
| 4 | 211,865 | [记录](../../../runs/t817_direction_control/memory_weighted_fork/t502_parallel_steering_03/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t502_parallel_steering_03/LOCAL_READBACK.json) |
| 5 | 120,196 | [记录](../../../runs/t817_direction_control/memory_weighted_fork/t502_parallel_steering_04/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t502_parallel_steering_04/LOCAL_READBACK.json) |
| 6 | 312,898 | [记录](../../../runs/t817_direction_control/memory_weighted_fork/t502_parallel_steering_05/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t502_parallel_steering_05/LOCAL_READBACK.json) |
| 7 | 210,196 | [记录](../../../runs/t817_direction_control/memory_weighted_fork/t502_parallel_steering_06/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t502_parallel_steering_06/LOCAL_READBACK.json) |
| 8 | 111,961 | [记录](../../../runs/t817_direction_control/memory_weighted_fork/t502_parallel_steering_07/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t502_parallel_steering_07/LOCAL_READBACK.json) |
| 9 | 356,623 | [记录](../../../runs/t817_direction_control/memory_weighted_fork/t502_parallel_steering_08/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t502_parallel_steering_08/LOCAL_READBACK.json) |
| 10 | 71,758 | [记录](../../../runs/t817_direction_control/memory_weighted_fork/t502_parallel_steering_09/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t502_parallel_steering_09/LOCAL_READBACK.json) |
| 11 | 193,987 | [记录](../../../runs/t817_direction_control/memory_weighted_fork/t502_parallel_steering_10/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t502_parallel_steering_10/LOCAL_READBACK.json) |
| 12 | 108,437 | [记录](../../../runs/t817_direction_control/memory_weighted_fork/t502_parallel_steering_11/AUDIT.json) | [68 件](../../../runs/t817_direction_control/memory_weighted_fork/t502_parallel_steering_11/LOCAL_READBACK.json) |

[登记协议](T502_PARALLEL_STEERING_PROTOCOL.md) · [逐项原件路径及统计](../../../runs/t817_direction_control/t502_parallel_steering_report/PAIRED_RESULTS.json)
