# 北侧扩展带的整车末段余量准备

西北箱只因全车场界余量 0.127187 米低于 0.30 米关闭。复用已核姿态条件下 26 项全高碰撞几何的外包和原 0.30 米门。限定两套已过原生零步的北侧场界，北侧原粗筛连续带 x∈[−6,6]、y∈[7,8]，固定西向、3.70 米参考直段。以目标位置用 0.25 米整格覆盖该带，整格连续变化，参考起点始终在同一目标的正东 3.70 米。不改变航向、种子、执行器或环境。终点之前 1.30 米、之后 1.00 米及双侧 0.18 米沿用旧整车末段见证。报告全部格和四邻连通分量。 [西北固定失败](../northwest_apron_inner_box_static_gate/FINDINGS.md) · [北侧路径初筛](../north_band_route_screen/FINDINGS.md) · [零步西北场界](../northwest_corner_box_departure_zero_step/FINDINGS.md) · [零步东北场界](../northeast_reentry_two_post_zero_step_recovery/FINDINGS.md)

对每格整个姿态条件矩形求场界余量。关键段为距重置 0.15 米至目标前 0.65 米，与原 58 条许可轨迹连续覆盖箱求保守分离，内含 5 条越界仅排重。已有决策折线改用逐段矩形覆盖作为准备的保守近似，逐物理档仍用 100 步覆盖箱。起终点分别以整格与原许可谱系最小分离。主算取各边数组极值，冷审按边及覆盖箱标量复核。扣 1 微米尺度余量后场界至少 0.30 米、路线和起终点各至少 0.65 米才形成区域。格失败只对其整格证书负责，边缘点可能尚可。几何、障碍首见和独立终局另待固定并核验。无候选点、无训练选用、无在线地图或规划。 [58 条许可档合同](../northwest_apron_inner_box_release/PROTOCOL.md)

2026-12-08 核阅 LaValle 的平移配置空间论述、Ericson 出版目录的 AABB 检查与 COLT 2025 连续控制闭环反例摘要。仅借用平移外包证明几何下界。使用仓库已经核验的 Stage 车辆和档案。 [平移空间](https://lavalle.pl/planning/bookbig.pdf#page=174) · [包围盒](https://www.routledge.com/Real-Time-Collision-Detection/Ericson/p/book/9780429099892) · [闭环反例](https://proceedings.mlr.press/v291/simchowitz25a.html)

共 384 格证书，每场界 192 格；历史读取有界为 58 条和 20,000 个以内的路线覆盖箱。零新增原生、物理、前向、采样、更新及验收。主冷 14／15，各一完整物理核的一逻辑线程、CPU-only、独享目录。准入连续 30 秒隔离含 SMT，失守仅暂停 Stage，重新隔离才能恢复。准入 120 秒，主冷各 85 秒，科学总 240 秒；8 GiB、零 Swap、盘余 40 GiB 以上、runs 9.95 GiB 加 128 MiB 余量，块 2 MiB、单件 192 KiB。已有备份服务退出后才启动；单次备份准入 40 秒及全原件和索引读回 150 秒。
