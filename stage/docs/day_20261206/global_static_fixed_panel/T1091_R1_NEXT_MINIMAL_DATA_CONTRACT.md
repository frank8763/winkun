# T1091-R1 下一步最小数据合同

日期：2026-12-18

本合同用于解除 T1091-R1 的三个硬门。它只规定一次新的不可变导出，不启动风险头、Q 代理、Actor 或全场运行。

## 每个决策样本必须保存

```text
episode_id
layout_family_id
mirror_id
start_id
decision_index
decision_time_s
physics_step_index
sensor_time_s[6]
visible_mask[6,48]
observation[6,120]
observation_field_ids[120]
action_normalized[2]
action_physical[2]
action_support_id
action_support_low[2]
action_support_high[2]
future_window_s
front_clearance_m
rear_clearance_m
collision
terminal_status
censoring_reason
```

`decision_time_s` 和 `sensor_time_s` 必须来自同一单调时钟。`physics_step_index` 只能作为交叉核对字段。相对帧网格可以保留，但不能替代这两个时间数组。

## 字段级单位表

随数据包提供不可变的 `FIELD_UNIT_MAP.json`。每个字段一行，包含 `field_id`、`source_array`、`channel_index`、`unit`、`scale_transform`、`valid_range`、`is_input` 和 `is_label`。模型输入统一转换到合同单位，风险输出统一为 mm，原始米制标签保留原件。

至少要明确激光量程、位姿米制、航向弧度、速度和角速度、轮速、上一拍动作、净空米制、碰撞距离阈值及标签窗口单位。无法确认的字段进入隔离区，不允许用默认比例补齐。

## 连续动作支持

每个决策保存 `action_normalized` 和物理执行器动作，并给出该时刻的支持范围或支持集合。支持审计必须能计算冻结的 `d_max`，并记录动作饱和、执行器限幅和动作分支来源。只有三条固定干预分支的历史不能满足此字段。

## 通过顺序

1. 逐件 SHA、canonical row 和布局族去重。
2. 检查 `sensor_time_s <= decision_time_s`，检查历史长度和缺测掩码。
3. 核对单位范围和米到毫米的往返变换。
4. 核对未来窗口、终止状态和删失编码。
5. 计算动作支持和 `d_max`，确认连续 Actor 输出有可验证的支持范围。
6. 独立冷审通过后，才允许登记风险头拟合。风险头、Q 代理和 Actor 仍需分阶段登记。

任何时间、单位、标签或动作支持门失败，保持 `NO-GO`。不允许把当前代码派生的 500 Hz 和 0.2 秒相对时钟写成已记录的逐行时间戳。

## 当前缺口

T1091-R1 来源链 v2 已确认生产代码可复现 500 Hz、每 100 步一次动作和 0.2 秒相对网格，但 11,104 条封存轨迹均没有逐行时间键或单位键。当前 T997 数据每个历史只有 center、drive_a、drive_b 三条固定分支，无法计算连续动作支持。因此本合同是启动训练前的最小数据补齐项，不是训练授权。
