# 加宽布局南侧开口北行的静态来源资格

固定一个训练重置 `(0.665, −4.65, π/2)` 和目标 `(0.665, −2.33)`。场景沿用 T859 已审的加宽几何，九号圆柱沿世界 x 右移 0.60 米，场景指纹由 T864 的训练专用采集再次核对。用 21 项原静态底表计算加宽前后的开口和同一参考线间距。新通行候选的选择依据是固定开口中线。 [候选解析预检](../frozen_donor_source_reconcile_recovery/NEXT.md) · [T859 实际场景](../../t859_explicit_scene_geometry/PROTOCOL.md) · [T864 训练验证](../../t864_wide_training_root_qualification/FINDINGS.md)

固定关键段 `y=−3.60` 至 `−2.85` 的 65 个参考点。比较上一个静态筛查锁定的 20 条训练折线与 T864 两条加宽训练轨迹。逐条核角色、场景指纹与存档 SHA256，按真实折线最近距扣半段步长得到整段下界，要求均至少 0.65 米。保持圆柱位置不同的已审旧布局各自的哈希，在共同世界坐标核通道交叠。同类起点与目标各至少 0.65 米。 [上次排重](../south_rect_rear_lineage/PROTOCOL.md) · [T792 原折线](../t792_rescue_path/FINDINGS.md) · [固定训练身份](ROOT.json)

名义加宽参考线以及目标中心至最近静态表面分别至少 0.55 和 0.50 米。原窄布局同参考线须与九号圆柱相交。主算以缺口投影和向量距离核对全底表；独审用标量间隔及距离式。计算的对象是静止障碍及参考点。实车净空、局部首包和冻结端点终局各由此后独立合同验证。任何一项失败则按固定候选收尾。 [静态底表](../training_geometry_inventory/FINDINGS.md)

2026-12-07 登记前复核 LaValle §4.3.2、Hsu 等 ICRA 2003 摘要与窄道定义、Simchowitz 等 COLT 2025 正式摘要。分别取证几何平移的接触条件、通过空间对尺寸的敏感性及局部控制差无法替代闭环证据。Stage 只做固定坐标静态核对，后续实际导航仍用原局部观测和单执行口。 [构型障碍](https://www.lavalle.pl/planning/ch4.pdf#page=17) · [窄道原文](https://adacomp.org/wp-content/uploads/2016/01/icra03.pdf#page=1) · [闭环反例](https://proceedings.mlr.press/v291/simchowitz25a.html)

零新增初始化、完整原生、物理、前向、采样、更新及验收。主审各 80 秒，初等 110 秒，科学外层 450 秒，备份读回 130 秒。新增 2 MiB，单件 256 KiB。CPU14 单线程 CPU-only，SMT 连续隔离 30 秒、8 GiB 零 Swap，执行已有磁盘和空闲量限制。主审各自核对原件和源哈希，退出后读回全部备份成员和恢复索引。
