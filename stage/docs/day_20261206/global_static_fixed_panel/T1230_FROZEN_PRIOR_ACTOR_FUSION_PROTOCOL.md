# T1230 冻结旧 Actor 兼容与固定融合预检

## 目的
本块只验证历史端到端 Actor 是否能在当前安全强化学习观测合同下作为冻结初始化来源。它不是安全强化学习更新，也不是风险头或 Q 的修复。任何物理闭环和 Actor 更新均禁用。

## 事前固定候选与融合规则
候选按当前 T979 结果中同一 59 维输入、GRU24、2 维动作合同的两个已封存模型固定为 `ordinary_remaining` 与 `paired_remaining`。状态哈希分别为

- `ordinary_remaining`: `851888b5d0ea558f09f7575a4ce032de5c8906a3a9170e8e45e8725a0826dbd9`
- `paired_remaining`: `8189a4f4868599931e1ef6ec83d1c00f1ce9cebf968a0ad43fb4cadace0d649c`

源文件固定为 `stage/runs/t817_direction_control/t979_policy/fit/RESULT.json`，SHA-256 为 `19a93bc9175647a957cbfb9c0fe1397164253f5d357a76a29b531b0a2b151ae1`。唯一融合候选在读入任何结果前定义为逐张量等权平均

`theta_fusion = 0.5 theta_ordinary_remaining + 0.5 theta_paired_remaining`.

不使用投票、集成、运行时选择器、按标签选模型或任何后验调权。

T159 的已保存模型 `stage/current/outputs/stage_t159/consolidated_actor.pt`（SHA-256 `d0065843f6766407038bae679b32177b20991a429010bb3cb83872413f8ea570`）仅作兼容性对照。它的 Actor 键合同与当前 GRU 状态键不一致，因此不得强行加载。T221 只保留配方和历史哈希，当前没有可直接加载的模型二进制，也不在本块重建其旧监督步骤。两者均不参与融合。

## 输入与封存
输入清单 `stage/docs/day_20261206/global_static_fixed_panel/T1230_FROZEN_FUSION_INPUT_MANIFEST.json`，SHA-256 在登记时由清单固定，注册时以本地哈希固定，固定为既有 T1097 TRAIN 分区前八个族各一个已封存 `decisions.jsonl`。只读取每行的六帧观测包和当拍动作查询，不读取碰撞、终止、奖励、未来状态或任何标签。预测前后不进行标签解码。清单不是新留出集，也不用于调参。

## 预算、资源与硬门
- 0 个物理步，0 个 Actor 更新，0 个 Critic 更新，0 个优化器步骤。
- 仅 CPU 8--15、24--31，管理核 14。当前块不占用 GPU 计算。
- 角色 MAIN 与 CHECK 各独立重载两份源状态和融合状态，检查状态哈希、参数形状、动作范围、逐轨迹 GRU 重置和科学摘要逐字段一致。
- 通过条件是加载合同、独立重载和双路预测完全一致。它不能改变 T1091-R1、T1113 或任何训练前硬门的状态。
- 任何失败只保留原件，不重跑，不回退阈值，不启动 Actor。

## 预期解释
若通过，只能说明历史模型可以作为冻结初始化候选。它不能证明风险可辨识、风险校准、Q 排序、动作支持或闭环收益已通过，也不能称为安全强化学习效果。只有全部现有硬门独审通过后，才可另立有上限、有回退的真实 Actor 更新协议。
