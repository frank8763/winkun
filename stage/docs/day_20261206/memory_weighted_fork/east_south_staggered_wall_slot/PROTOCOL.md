# 东南外缘异向双墙的单一静态资格

锁定东界 9 米与南界 −10 米、初态 (7.85, −5.00) 朝南、目标 (7.85, −7.55) 及唯一训练谱系。右侧横矩形端头和左侧纵墙在纵向错开。西南横截箱体原档的两分支均进入目标 0.65 米后退离，东界交替柱的两分支均碰撞。本块静态核查两种不同侧向形状同时可见时，是否有独立进入路线，且目标前后是否还留有横向余量。东及南界条件在各自旧布局已使用；组合布局的原生地面与接触树待静态通过后另核。几何见证只用于资格筛选。 [西南末段](../southwest_box_terminal_readback/FINDINGS.md) · [东界交替柱](../east_extension_alternating_cylinders_endpoints/FINDINGS.md) · [北扩排除](../north_band_southbound_entry_space_recovery/FINDINGS.md)

沿用 52 条许可路线及既有 26 项验收身份元数据。旧东南越界档只用于排除。关键段 y∈[−6.75, −5.15] 的连续训练路线分离至少 0.65 米，另报起点至目标全段下界。起终点各离同角色旧身份至少 0.65 米，并纳入已关闭的南侧同侧柱。唯一正南见证延至目标后 1 米，末段从目标前 1.30 米至该点，整车几何另扣左右各 0.18 米的平移余量。沿用已审 26 项逐几何及现有保守姿态高度域，扣直线半采样间隔。全角度或条件净空均按同一口径整段通过，场界保守余量至少 0.30 米，参考点至少 0.30 米，目标至少 0.50 米。前置传感器原点及原 48 束，从初态向南 0／0.15／0.30／0.45 米各测一次，两壁分别在本侧 15° 至 80° 内从初始起可见且四处至少三处为 2.20 米以内首返回。

CPU14／15 各绑不同完整物理核的单逻辑 CPU，单线程、CPU-only，独享目录。含 SMT 连续隔离 30 秒及运行期持续监测。准入 120 秒、主冷各 85 秒、总限 240 秒。块合计 8 GiB、零 Swap，runs 9.95 GiB 加 128 MiB 预留，空闲盘大于 40 GiB，新增 2 MiB、单件 192 KiB，归档及索引读回 150 秒。主冷分别从锁定来源计算并逐字节对照。零初始化、原生回合、物理、策略前向、采样、更新和验收。任一门失败保留并关闭该根。静态全过后另立零步合同。无条件扫描。

2026-12-08 核读 BARN 论文第 II.B、III.A 和 III.B 节、作者数据与代码入口，以及 DWA 摘要与 Simchowitz 等 COLT 2025 摘要。BARN 把净空、侧向收窄和可见性分别度量；其 Jackal、Gazebo、360° 感测和规划基准与 Stage 前置 48 束及冻结局部 Actor 不同。本块沿用 Stage 连续几何与首返回门，未移植 BARN 代码、路线或规划器。DWA 的安全停驶要求说明静态通道只是几何条件；连续控制反例提供小命令差可能出现不同执行结果的一般背景。异终局仍由原生安全到达与完整未到达核验。 [BARN 论文](https://www.cs.utexas.edu/~xiao/papers/navdiffdataset_ssrr.pdf) · [作者实现](https://github.com/dperille/jackal-map-creation) · [DWA 原文](https://publications.ri.cmu.edu/storage/publications/pub_files/pub1/fox_dieter_1997_1/fox_dieter_1997_1.pdf) · [连续控制反例](https://proceedings.mlr.press/v291/simchowitz25a.html)
