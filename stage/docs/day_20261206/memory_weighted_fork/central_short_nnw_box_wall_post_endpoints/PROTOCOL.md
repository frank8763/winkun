# 中央 112.5° 短西北向固定根双端点

核静态与零步全原件、索引读回、登记退出和主冷一致性。固定同一训练谱系、种子 202612101420、重置、目标和场界 (−9, −10) 至 (7, 7)。沿用前段右箱及目标后左横墙端与右柱的锁定布局。冻结 T501 和 T786 各执行一次，复核两份权重及策略哈希。两臂从已核的同一 203 元素积分、120 维首包、姿态和四条实际执行历史精确起跑。原 48 束局部观测，单 Actor 和原执行口，物理步长 0.002 秒，每 100 步持有一个命令。每臂上限 34,697 步，合计 69,394 步。零优化器、采样或开发验收。

逐步记录姿态、场界与接触一致性，在首次越界或超域时行政截停。分别保全到达、碰撞、超时、越界、姿态超域与缺测。仅完整安全到达对完整碰撞或超时通过整回合异终局门。两角色分别从原轨迹复算两臂执行命令、计步及终局。最近目标距与偏角等仅作描述。结案记录固定根身份、原件和排重增量，八持有资格须另行登记。

CPU14／15 各单核单线程、CPU-only、含 SMT 连续隔离 30 秒、8 GiB 零 Swap 和现行磁盘门。准入 120 秒，角色各 370 秒，总限 520 秒，原件和归档 18 MiB，单件 8 MiB。第二卷归档准入 40 秒、远端逐件与索引读回 150 秒。备份故障仅在已有额度内恢复传输。 [正式静态](../central_short_nnw_box_wall_post_static/FINDINGS.md) · [零步读回](../central_short_nnw_box_wall_post_zero_step/BACKUP_READBACK_RECEIPT.json)

2026-12-10 核对 TaSIL 的增量输入到状态稳定条件和 Simchowitz 等对连续控制闭环误差的反例。两项研究对应不同条件，本块直接用原生闭环终局判断。东向 2.40 米零步全过、端点双碰撞的存档说明本根仍须重新核实际终局。 [TaSIL](https://proceedings.neurips.cc/paper_files/paper/2022/file/7f10c3d66c3b7863a9cda255dcac5bb7-Paper-Conference.pdf) · [连续控制反例](https://proceedings.mlr.press/v291/simchowitz25a.html) · [东向双端点](../short_eastbound_tandem_post_box_endpoints/FINDINGS.md)
