# T860 加宽布局的冻结 T786 四项资格

固定 T845 已核 T786 第四批末检查点。按 T858 的顺序对旧 dev_task6_21、旧 hold_task6_06、新 sector2、新 sector5 各跑一次。每项先逐位重建原 T792 窄布局初态，再按 T859 调用原 Stage 加宽操作，按实测加宽场景 SHA、全积分、首观测、目标和时钟检查，首次动作前必须满足。一个冻结 Actor 按已有本地观测外部接口运行，不接入规划、路径或运行时教师。四项结果只作评估。 [冻结模型历史基线](../t845_t786_baseline_provenance/FINDINGS.md) · [实际布局](../t859_explicit_scene_geometry/FINDINGS.md) · [复验顺序](../t859_explicit_scene_geometry/SCENE_REPLICATION_NEXT.md)

并列同一 T786 的原布局读数。各项记录安全到达、碰撞、越界、超时和缺测。只有四项实际安全才进入已锁定的更早策略两新项资格。Procgen §2–3 和作者运行接口区分训练关卡范围和评估关卡。其固定序列实验表明少量固定终局无法支持场景总体泛化。本项仅以同一障碍结构的历史加宽配置验证四项基线，不新增外部软件。 [Procgen 正文](https://proceedings.mlr.press/v119/cobbe20a/cobbe20a.pdf) · [作者实现](https://github.com/openai/procgen) · [Stage 既有传感/积分处理](../../../experiments/t331_policy_prefix_retry/recorder.py)

最多四原生、116,062 物理步、10 次调用（四零步、四回合、工作器进退），主算 260 秒含 25 秒收尾、冷审 75 秒、科学外层 510 秒、Release 及索引读回 140 秒、新原件 6 MiB。冷审对保存的实际因果载荷、终止与成本重算，零新增物理，捕获到的期限删失单列。零梯度或优化器。CPU14 单线程 CPU-only、含 SMT 连续 30 秒隔离、8 GiB 零 Swap、沿用磁盘限额。
