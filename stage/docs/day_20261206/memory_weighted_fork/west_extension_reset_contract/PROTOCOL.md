# 单侧扩展场界的 Stage 零步重置及计账核验

独立使用一个诊断姿态 (−7.25, 0, 0) 与目标 (−6.20, 0)，保持原 21 障碍和物理模型。诊断姿态不作为训练根或终局。经原始中性 Stage 工厂生成载体后，在首决策前按新西界 −9、其余三边 ±7 米的矩形规则完成一次确定性重置。仅在此实验的进程专用入口启用该场界。读取真实首包、目标、位姿、时钟、全部积分、接触和场景几何，主冷独立核对 48 束射线与实际 120 维目标字段。旧入口的原身份记录无需重载。 [扩展证据](../west_extension_boundary_audit/FINDINGS.md) · [旧构造](../../../../experiments/t650_reset_contract_repair/consistent_reset.py)

以固定合成序列检验边界记账。四边分别用等于边界及刚超出的双精度值，另外包含双边同时超出和同一序列多时点出界。计算四侧首次事件及全段坐标极值，主算逐数组比较，冷审逐行扫描。含等边界点的序列按界内，出界按严格越过。原生终止位与行政缺测继续各自保留，合成样例不计真实回合。待新训练根通过静态并锁定源后，该记账仍须接入它的逐物理步实际执行核验。 [旧终局评分](../../../../experiments/t817_direction_control/memory_weighted_fork.py)

2026-12-07 核对 MuJoCo 的位置正向接口以及 Gymnasium 对终止与截断的区分。固定使用原因果状态、原历史见证和单一执行出口，场界仅用于实验记录。 [正向计算](https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html#mj-forward) · [终止及截断接口](https://gymnasium.farama.org/api/env/#gymnasium.Env.step)

CPU14／15 各单核单线程 CPU-only、含 SMT 连续隔离 30 秒、合计 8 GiB 零 Swap。准入 120 秒，主冷各 85 秒，科学墙钟 240 秒，备份逐成员 150 秒，新原件 2 MiB、单件 192 KiB。各一次诊断零步，无完整回合、物理步、模型前向、采样、更新、验收。
