# 东南纵矩形固定根的冻结端点对照

以本根的条件静态资格、连续净空保守校正、原生零步独审和逐成员备份读回均通过为准入条件。锁定此前登记的七号矩形移位、南界 −9 米、训练重置与目标、真实积分和 120 维首包。本块在该根上各执行一次冻结 T501 和 T786。两臂从同一初态与零循环状态自主闭环，以原 100 步持有、原目标判定、原局部观测和单一出口执行实际命令。  
[固定根](../southeast_extension_longitudinal_box/ROOT.json) · [连续净空复核](../southeast_extension_longitudinal_box_clearance_readback/FINDINGS.md) · [零步合同](../southeast_extension_longitudinal_box_zero_step/PROTOCOL.md)

每物理步先计费并保存盲于结局的原生碰撞、到达和超时旗标，再核参考点场界、整车高度证书适用的底盘和七轴姿态、接触读数是否一致。第一次违规即截停，并保留同一步的原始旗标。碰撞与到达同时出现时按碰撞判定。分开记录到达、碰撞、超时、越界、缺测及姿态超域。只有在域内的完整安全到达与完整碰撞或超时配对，才计入异终局家族。优先检验 T501 未到达而 T786 安全到达的反向对照。主冷各自复算两臂逐决策的冻结命令、每一步计费与原旗标，以及首次真实命令差之前的同一前缀。共同前缀后的干预须另立合同。  
[反向资格](../reverse_qualification/PROTOCOL.md) · [截停合同](../drive_domain_stop_contract/FINDINGS.md)

CPU14 和 CPU15 绑定两个独立物理核，每角色单线程、CPU-only、独享目录，含 SMT 兄弟连续隔离 30 秒，运行中持续监测。资源冲突或截止按合同收尾。总计两次参考重置、最多两完整原生回合和 69,394 物理步，零采样、优化器更新及验收。准入等待最多 120 秒，主冷各 370 秒，科学总墙钟 520 秒。块合计 8 GiB、零 Swap。新增 18 MiB、单件 8 MiB，沿用 runs 9.95 GiB、预留 128 MiB 及空闲盘 >40 GiB。备份和读回另限 150 秒，归档在 RAM 中逐包生成，单包上限 16 MiB。服务和登记身份全部退出后原件及索引逐成员远端读回。任一门失败须保留结果并关闭固定根，禁止补跑已有或删失回合。记忆及权重消融不在本块授权内。

2026-12-07 复核 MuJoCo 官方步进入口和 Gymnasium 的终止与外部截断教程。沿用本项目原生时钟与旗标，行政截停单列。连续动作闭环误差的作者摘要及 Stage 双柱原生反例支持以真实终局验收。外部论文的模仿学习假设与本次冻结端点对照不同，本轮应用的是实测命令核查方法。阅读范围限官方对应章节与作者摘要。  
[MuJoCo 步进](https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html#mj-step) · [Gymnasium 截断口径](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/) · [连续动作反例](https://proceedings.mlr.press/v291/simchowitz25a.html) · [Stage 双柱结果](../east_extension_alternating_cylinders_endpoints/FINDINGS.md)
