# 东侧扩展带固定南向参考的整车余量准备

东南旧双墙根场界由东侧相机限制，加入末段余量后下界为 −0.030780 米。西北端点缺测根保持封存，起终点新增入排重。此次在已核东南场界内，以南向 3.70 米的固定直段探索离东界更远的可用区域。只分析 x∈[6,8]、y∈[−6.50,1.50] 的 256 个 0.25 米目标整格，起点在各目标正北 3.70 米。保留已核全部 21 项原障碍，暂不选择具体布局、种子或重置。 [旧双墙失败](../east_south_staggered_wall_slot_recovery/FINDINGS.md) · [东南原生场界](../southeast_same_side_box_post_eastbound_zero_step/FINDINGS.md) · [西北接续](../northwest_reserve_same_side_box_post_endpoints_entry_readback/NEXT.md)

主算与冷审按已有方法分别从 58 条许可档重建连续覆盖盒，含五条只供排重的越界档。关键段距起点前进 0.15 米至目标前 0.65 米。核每整格含全部目标平移的起终点分离和原场地分离，均至少 0.65 米。刚体朝向固定，逐几何旋转 26 项已审全高包络，计入已审姿态补偿，核沿程和末段至原障碍的净空及场界。末段覆盖目标前 1.30 米、后 1.00 米，横向各 0.18 米。场界保守下界至少 0.30 米，原障碍净空须正。主算数组极值，冷审标量复算并与主算科学结果逐字节对照。保留所有整格和四邻连通区。通过的整格仍需固定独立布局、正式逐几何及原 48 束早见门。 [末段证书](../north_terminal_reserve_preparation/PROTOCOL.md)

2026-12-08 核阅 BARN 关于场地几何难度及其作者环境生成入口，并复查 COLT 2025 连续动作闭环反例摘要。Stage 只用既有原生场界、逐几何车体下界和历史档案。 BARN 的场景、路径与控制器均未引入。 [BARN 论文](https://www.cs.utexas.edu/~xiao/papers/navdiffdataset_ssrr.pdf) · [作者仓库](https://github.com/dperille/jackal-map-creation) · [闭环反例](https://proceedings.mlr.press/v291/simchowitz25a.html)

CPU 14／15 各占一完整物理核的一逻辑线程，独享目录，CPU-only。两角色启动前含 SMT 连续隔离 30 秒，运行中重叠只暂停 Stage，在原截止内重新连续隔离才继续。准入上限 120 秒，每角色 85 秒，科学总墙钟 240 秒。零初始化、前向、物理、原生回合、学习和验收。块内存 8 GiB、零 Swap，空闲盘大于 40 GiB，runs 9.95 GiB 加 128 MiB 余量，块新增 2 MiB，单件 192 KiB，备份准入 40 秒，原件和索引逐成员读回 150 秒。任何缺测均留档。
