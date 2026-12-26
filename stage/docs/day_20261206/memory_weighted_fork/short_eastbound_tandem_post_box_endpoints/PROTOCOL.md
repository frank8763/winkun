# 东向 2.40 米固定双端点

核静态、零步全部原件、索引、远端读回、主冷一致性及登记进程退出。沿用已锁串列双柱及左横箱、独立训练根、种子 202612101255、0.7° 航向。分别执行冻结 T501 和 T786 各一次。每臂从已核 203 元素积分、120 维首包、实际姿态及四条历史精确起跑。使用原 48 束、单一执行出口、0.002 秒步长、100 步持有。每臂至多 34,697 步，合计至多 69,394 步，零优化器、采样和开发验收。

每步核场界和原姿态域、碰撞一致性和终止旗标。首个越界或超域行政截停。终局保留安全到达、碰撞、超时、越界、姿态超域及缺测。只接受完整安全到达对完整碰撞或超时作为整回合异终局。最近目标距、目标偏角、进入 0.65 米、从最小距离退离 0.15 米以及恢复仅用于描述。原地形的训练覆盖及目标证据封存。两角色分别从轨迹复算两个端点的全部执行命令、计步及终局。结果和行政缺测均关闭本根，记录可用的后续排重覆盖。八持有须另行登记。

CPU14／15 各单核单线程、CPU-only、连续 30 秒 SMT 隔离、8 GiB 零 Swap 和现行磁盘限额。准入 120 秒、角色各 370 秒、总限 520 秒、原件及归档 18 MiB、单件 8 MiB。第二卷归档准入 40 秒、远端读回 150 秒。备份可在原有恢复额度内仅重试传输。

2026-12-10 核对 Ross 等的执行策略诱发观测分布与 TaSIL 的稳定性条件。两项工作支持将共同初态与实际闭环结果分别核验，TaSIL 的扰动界需要额外的闭环稳定性条件。本块沿用 Stage 原计步和姿态域，既有北侧三柱两策略首令不同仍双到达的反例保留。 [Ross 等论文](https://proceedings.mlr.press/v15/ross11a/ross11a.pdf) · [TaSIL 论文](https://proceedings.neurips.cc/paper_files/paper/2022/file/7f10c3d66c3b7863a9cda255dcac5bb7-Paper-Conference.pdf) · [三柱固定端点](../north_shallow_three_posts_endpoints/FINDINGS.md) · [本根静态读回](../short_eastbound_tandem_post_box_static/BACKUP_READBACK_RECEIPT.json) · [本根零步读回](../short_eastbound_tandem_post_box_zero_step/BACKUP_READBACK_RECEIPT.json)
