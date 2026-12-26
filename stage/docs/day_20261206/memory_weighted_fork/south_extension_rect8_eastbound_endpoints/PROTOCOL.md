# 南界外八号矩形首个冻结端点对照

采用已通过静态和原生零步双审的单一训练家族。两个冻结分支 T501（权重 0）和 T786（权重 1）各从同模型、积分状态、120 维首包、目标和零循环状态一次闭环。二者在各自的 CPU14／15 工作者中单独执行，同一 100 物理步持有、局部观测和原生执行契约。全程冻结模型，无随机探索或额外输入。 [固定根](../south_extension_rect8_eastbound/ROOT.json) · [原生零步](../south_extension_rect8_eastbound_zero_step/FINDINGS.md)

操纵前核初态身份。每个原生步先计费，按南界 −9 米及其他三侧原界核车体参考点，记录底盘位置与四元数、七轴行驶姿态、原生到达／碰撞／超时旗标和真实命令所属持有。姿态越域、越界或缺测首步立即截停，截停的持有不形成普通训练决策。双终止同时保留原样。只有域与场界始终合格的原生终局才参加异终局资格；到达且无接触为安全到达，碰撞与超时可计终局未到达，截停和缺测单列。碰撞和到达同报按碰撞判定。任意方向的新独立安全到达／未到达一对满足第二家族门；T786 安全到达且 T501 在域内完成碰撞或超时则另计反向证据。比较首次执行命令分歧和此前决策散列。同根独立整回合只给出端点对照。 [截停接口](../drive_domain_stop_contract/FINDINGS.md) · [反向资格](../reverse_qualification/PROTOCOL.md)

固定只跑两次重置和最多两个闭环，共 69,394 原生步。主冷分别从原冻结分支重算每个实际命令及逐步姿态、计费和原生终局。复核只读，不增加重置或物理。零验收、策略或 Value 更新。两角色每人 CPU 单核单线程 CPU-only，物理核及 SMT 连续隔离 30 秒，块合计 8 GiB 零 Swap。准入 120 秒，主冷各 370 秒，科学墙钟 520 秒，备份 150 秒。新增不超过 18 MiB、单件 8 MiB，晚于预算的统计不补跑。原件和逐成员读回索引保留。 [旧端点协议](../endpoint_qualification/PROTOCOL.md)

2026-12-07 查阅 MuJoCo 步进和 Gymnasium 对原生终止、外部截断的接口。原生与行政条件分别计账。控制量小差异可累积成闭环差异，不能由静态净空或近似命令推出分支优劣。 [步进接口](https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html#mj-step) · [截断口径](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/) · [连续动作反例](https://proceedings.mlr.press/v291/simchowitz25a.html)
