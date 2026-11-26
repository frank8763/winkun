# T732 准备：TD3 一手实现静态审查

2026-11-26。仅联网读取源码、文档和本地 Stage 文本；未导入/实例化模型，未运行 forward、backward、optimizer 或 native simulator。以下梯度结论来自计算图静态分析，不冒充实测梯度审计。T732 尚非获准启动的新学习窗口。

## 结论与拟采用范围

采用原作者 sfujim 的标准 TD3 更新规则，并自行实现 128×128 的 Actor 与双 Critic；保持 Stage 120 维因果输入及已固定的原生两维动作契约。所有 Actor/Critic 层都必须通过普通可微调用接入损失。这是 **Stage 上的 TD3 基线**，不是 Cimurs 论文/仓库的精确复现，也不是持续学习方法或抗遗忘结果。没有据此启动训练。

## 固定审查版本

| 来源 | 本次实际解析的提交 | 文件 SHA256 |
|---|---|---|
| [Cimurs train](https://github.com/reiniscimurs/DRL-robot-navigation/blob/1adfe511d6f3ff5d7d3bdc357914501c29646c39/TD3/train_velodyne_td3.py) | `1adfe511d6f3ff5d7d3bdc357914501c29646c39` | `50b550d5cbbbfb85665b52acc10302ff12deae20c2b412df6df0c5e743cbe27a` |
| [Cimurs env](https://github.com/reiniscimurs/DRL-robot-navigation/blob/1adfe511d6f3ff5d7d3bdc357914501c29646c39/TD3/velodyne_env.py) | 同上 | `efe483ac8c1927ade9e2131a761ab43d385b7024a36cf955ebb00e55bc248cc4` |
| [sfujim TD3](https://github.com/sfujim/TD3/blob/34770ccdcb51df6f6c7d85c1ba7e40d71b940d16/TD3.py) | `34770ccdcb51df6f6c7d85c1ba7e40d71b940d16` | `70bec1b3b9e7c623e732c1f81d95fb30618a550919bfcbaeea31c82d54754df0` |
| [sfujim main](https://github.com/sfujim/TD3/blob/34770ccdcb51df6f6c7d85c1ba7e40d71b940d16/main.py) | 同上 | `507a93012bdd1d83f61947d7ab40074085311aecd918f610bf00fe9cc39c2f24` |

提交通过 GitHub commits API 解析，原始文件在该不可变提交下重新读取并 SHA256；未把 main/master 当不可变标识。

## 1. Cimurs Critic 中间层的梯度断开：确认的源码问题

Cimurs train 的 `Critic.forward` 第 66–81 行先调用中间 `nn.Linear`，却丢弃返回值；真正进入 Q 的是对 `.weight.data` 的矩阵乘法与 `.bias.data`。因此 `layer_2_s`、`layer_2_a`、`layer_5_s`、`layer_5_a` 的四个权重和四个 bias 均没有通往损失的 autograd 路径；其中两个 state-side bias 连数值计算都未使用。把它们列入 Adam 参数并不能使它们更新。[源码](https://github.com/reiniscimurs/DRL-robot-navigation/blob/1adfe511d6f3ff5d7d3bdc357914501c29646c39/TD3/train_velodyne_td3.py#L66)

PyTorch 明确 `.data` 与原计算历史无关且 `requires_grad=False`，支持以上推断。Actor 自己三层的路径仍连接；Q 对 action 的导数也可穿过当作常数的 action 权重，因此**不是整个 Actor 无法训练**。先前文献笔记仅称 Actor 全参更新仍成立，不能扩写成该仓库 Actor+Critic 所有层均训练。[PyTorch 官方说明](https://pytorch.org/blog/pytorch-0_4_0-migration-guide/)

sfujim 的 Q1/Q2 前向将拼接后的 state/action 依次通过正常 `nn.Linear`，中间层均连接；策略目标为 `-Q1(s,actor(s)).mean()`，目标分支在 `no_grad` 中计算。目标参数的 Polyak copy 与 inference 的 `.data.numpy()` 不等于前向中对在线权重 `.data` 的错误。[官方 TD3.py](https://github.com/sfujim/TD3/blob/34770ccdcb51df6f6c7d85c1ba7e40d71b940d16/TD3.py)

准备验收应以后续获准的纯合成梯度检查确认：每个应训练参数梯度存在且有限；用足够多非退化合成状态避免 ReLU 死区导致单 batch 偶然零梯度。当前未执行该检查。

## 2. 真实任务终止与外部截断不能照搬旧 done_bool

Cimurs 将碰撞/到达合在 env.done，在恰好达到 `max_ep` 时却无条件令 replay done 为 0；碰撞或到达若恰好与步上限重合，也可能被错误 bootstrap。sfujim 的旧 Gym main 亦使用“达到环境步上限就 done_bool=0”的简化写法，应学习其 TD3 更新而非复制该事件判别。[Cimurs train 末段](https://github.com/reiniscimurs/DRL-robot-navigation/blob/1adfe511d6f3ff5d7d3bdc357914501c29646c39/TD3/train_velodyne_td3.py#L315)、[sfujim main](https://github.com/sfujim/TD3/blob/34770ccdcb51df6f6c7d85c1ba7e40d71b940d16/main.py#L115)

Stage 如定义“必须在固定 horizon 内安全到达”，该 deadline 是任务终止，bootstrap=0；不是看见 TIMEOUT 一词就默认属于外部截断。剩余任务时间须在 120 维观测中的已登记字段正确表达，准备阶段需明确字段、单位、终态值。机器预算/worker 异常是行政删失，不是任务失败；没有有效最终 transition 时不要塞入 replay。若另行登记允许外部截断 transition，必须保留真正截断前 next_state，而非 reset 后 observation，并按继续任务语义处理。[Gymnasium 官方时间限制说明](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/)、[Pardo 等原论文](https://arxiv.org/abs/1712.00378)

## 3. 动作与探索必须采用同一语义

Cimurs Actor 输出 [-1,1]²，replay 保存该坐标动作，发送环境前把第一维映射为 `(u+1)/2`；Gazebo 再直接赋给线速度，第二维赋给角速度。它是前进速度/角速度契约，不能再叠加到 Stage 已有 drive/steer 映射。[train](https://github.com/reiniscimurs/DRL-robot-navigation/blob/1adfe511d6f3ff5d7d3bdc357914501c29646c39/TD3/train_velodyne_td3.py#L315)、[env](https://github.com/reiniscimurs/DRL-robot-navigation/blob/1adfe511d6f3ff5d7d3bdc357914501c29646c39/TD3/velodyne_env.py#L143)

Stage 必须固定一套 [-1,1] 原生动作坐标：Actor、行为探索、replay action、Critic action、target smoothing 以及部署输入一致。裁剪后的实际行为动作进入 replay，不能保存未执行的噪声提案。动作幅度噪声在该坐标中定义；不移植作者近障碍随机覆盖，除非另行明示注册。官方 TD3 也按 action scale 缩放 target noise。[sfujim main](https://github.com/sfujim/TD3/blob/34770ccdcb51df6f6c7d85c1ba7e40d71b940d16/main.py#L79)

## 4. 折扣、奖励、更新计数的移植边界

Cimurs env 每步约 0.1 秒，训练 discount=.99999；奖励为到达+100、碰撞−100，其余速度/转向/净空项。上述配置不是 Stage 奖励，不应静默移植。固定 Stage reward contract 后，若每个 action hold 含 k 个物理步，继续价值因子应是 `gamma_native**k`（或事前登记的等价物理时间因子）；hold 内 reward 的聚合/折扣规则也必须明确，不能把决策步与物理步的 gamma 混为一谈。[作者 train/env](https://github.com/reiniscimurs/DRL-robot-navigation/tree/1adfe511d6f3ff5d7d3bdc357914501c29646c39/TD3)、[Stage 已有时间对齐示例](../../../experiments/t726_joint_training/t726_learning.py)

另一个差别是 Cimurs 的延迟更新条件用每次 train 调用内的局部 `it`，每回合重置；sfujim 用持久 `total_it`。Stage 应保存全局 Critic 更新计数，以其驱动 delayed Actor 与 target 更新，并在 checkpoint 中保留计数、online/target 权重、optimizer、replay、RNG、配置和任务进度，不能把作者只保存 Actor/Critic 权重的例子称完整恢复。[两实现源码见上表]

上述选择只形成可审查的基线准备条件；全参数梯度连通也不保证导航能学会、泛化或旧任务不遗忘。
