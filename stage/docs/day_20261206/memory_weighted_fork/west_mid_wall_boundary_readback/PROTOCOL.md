# 西侧中部纵墙的双西界轨迹只读诊断

用同一固定根已经独审和逐成员备份的原始两臂位置、四元数和实际命令，复核每一步时钟、原旗标及西界 x=−9 米的首次跨越。预锁见证弧末纵坐标、从该处起首次偏西超出 0.18 米横向余量、目标前 1.30／0.65 米首入、首次达到目标纵坐标、最近点、最近点后 500 步、最后界内步及越界步。每项留位置、目标距、绝对航向、目标偏角、向西偏差、前至多 100 步的平均世界速度与实际持有命令。缺少某一事件保留缺项。核两臂偏离相对最近点的先后和截停时退离量。诊断只说明已观察到的时序和位置，因果与未截停结果仍须保留为未决。 [固定终局](../west_mid_wall_release_northbound_endpoints/FINDINGS.md) · [静态参考](../west_mid_wall_release_northbound/FINDINGS.md) · [先前南界档](../southeast_extension_longitudinal_box_boundary_diagnosis_recovery/FINDINGS.md)

沿既有 54 条许可清单登记两条西界档作排除用途，锁 x 轴、西侧、−9 米、原始空旗标、消耗步数及原件哈希。西界档禁止进入完整训练终局、配对记忆或权重学习。关闭根和静态布局保持。CPU14／15 各用独立完整物理核一个逻辑 CPU，单线程、CPU-only、独用目录。含 SMT 连续隔离 30 秒并持续核验。准入 120 秒，两个角色各 85 秒、总限 240 秒，合计 8 GiB、零 Swap、空闲盘大于 40 GiB、runs 9.95 GiB 加 128 MiB 余量。块新增 2 MiB、单件 192 KiB、远端逐成员及索引核验 150 秒。两角色分别按矢量与逐行计算，结果逐字节核对。零初始化、原生回合、物理步、前向、采样、更新和验收。任一来源、独审或预算不符则保留并收尾。

2026-12-08 核读 Hoffmann 等 ACC 2007 的横向偏差与航向定义及反馈背景，检查 BARN 净空与作者代码入口、Simchowitz 等 COLT 2025 连续闭环误差摘要。本块只从 Stage 原档读几何偏差，离线参考使用 Stage 参考点及锁定北向见证，控制时钟、车体和执行与上述论文基准不同。未引入显式路径跟踪、地图、规划器或外部数据。 [ACC 原文](https://ai.stanford.edu/~gabeh/papers/hoffmann_stanley_control07.pdf) · [BARN 原文](https://www.cs.utexas.edu/~xiao/papers/navdiffdataset_ssrr.pdf) · [BARN 作者实现](https://github.com/dperille/jackal-map-creation) · [COLT 反例](https://proceedings.mlr.press/v291/simchowitz25a.html)
