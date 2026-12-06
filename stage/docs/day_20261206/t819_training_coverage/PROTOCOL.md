# T819 训练起点的当前策略覆盖资格

T818 两个等幅候选都在开发旧验收 dev_task6_21 碰撞。它们使用的训练记忆只有 dev_task6_20 的两个同状态干预截面。下一项先确认能不能用同一更新中、由当前策略采到的完整旧成功历史取代孤立截面。只在已有训练专用 reset dev_task6_20 做一对冻结确定性闭环，保留 dev_task6_21 和其他验收起点作为只读验收。

同一场景、积分初态、目标和上限依已审种子 2 记录的精确哈希锁定，依次评估 T817 修正 KL 序列 U 第二块末和第三块末的精确 Actor 检查点。第一份在原验收中保旧，第二份在原验收中出现遗忘。两次自主运行只改 Actor，使用同一局部观察、循环初始化和原生确定性模式。以原生到达、无碰撞、无超时无越界为合格。前者到达时，才允许把它产生的完整训练专用历史作为以后回放候选。若后者同时失败，则建立与前一设置一致的训练侧旧损失见证。两者都到达说明这个训练 reset 当前未构成遗忘见证；前者失败则没有当前旧成功历史。均如实报告，当前实验不训练、不新增地图或封存点。

DAgger 的学习者访问分布论证说明同一控制器变化会改变之后访问的观察；CLEAR 等行为克隆记忆已是成熟基线。此项只检验可取得的覆盖资格，后续若存在当前成功历史，须控制目标 Actor、行数、PPO 数据与更新预算，再比较当前策略生成的完整历史与既有训练归档。开发和封存验收不进入训练。这里无专家部署接管，也无现场再训练。[DAgger 原文](https://proceedings.mlr.press/v15/ross11a/ross11a.pdf) · [记忆方法一手综述与局部边界](../t818_recovery_memory/PRIMARY_REVIEW.md)

固定 2 个原生回合、46,668 物理步、5 条计费命令，含一个零步 reset 与 worker 启停。零 Adam、反向和投影。主算 130 秒、独立冷审 60 秒、备份完整读回 180 秒，原件新增最多 3 MiB。Stage CPU14 单线程、连续 30 秒物理核隔离、8 GiB 无 Swap，盘预算维持原限制。

2026-12-06 查阅 DAgger 第 2–3 节、CLEAR 第 3 节、TaSIL 第 2–3 节及 TaSIL 作者仓库说明。CLEAR 在 Atari 控制中混合 V-trace 与历史策略克隆，Stage 此轮只比较同重置的两条原生闭环。TaSIL 给出了示范分布上的小误差仍可因反馈累积而产生大轨迹差异的条件与分析。当前 Stage 没有验证所需的增量稳定性或可查询教师。即使通过覆盖资格，也需要保留独立闭环验证，未移植论文实现。 [DAgger](https://proceedings.mlr.press/v15/ross11a/ross11a.pdf) · [CLEAR](https://proceedings.neurips.cc/paper_files/paper/2019/file/fa7cdfad1a5aaf8370ebeda47a1ff1c3-Paper.pdf) · [TaSIL](https://proceedings.neurips.cc/paper_files/paper/2022/file/7f10c3d66c3b7863a9cda255dcac5bb7-Paper-Conference.pdf) · [TaSIL 作者代码](https://github.com/unstable-zeros/tasil)
