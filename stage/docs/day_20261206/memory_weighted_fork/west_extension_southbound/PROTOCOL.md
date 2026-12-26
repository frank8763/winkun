# 西带北段南向固定根的全车静态资格

固定唯一训练布局、重置、目标、朝向与时钟。仅水平移位原三号圆柱，核 38 条许可训练折线、先前关闭根起终点及 26 项验收身份元数据。新增比较上一西带北向固定弧的连续下界，仅从原草案几何重建该名义弧。任一关键路线分离小于 0.65 米即停，起点或目标对已有对应位置小于 0.65 米亦停止。验收身份仅核精确或成对近邻。 [固定候选](ROOT.json) · [已关闭北向候选](../west_extension_northbound/FINDINGS.md)

朝南初始切线与唯一后轴恒曲率右弧由原轴距和参考点偏移解析确定。固定关键段 0.10–0.24 弧度与整弧各 65 点，与旧北向名义弧比较时两条曲线的弧间误差均扣除。对 21 障碍及四侧扩展边界核 26 个全角度几何，沿用定向底盘盒及 1 厘米工程余量。与北向实现使用同一几何计算，将整个新场旋转 π 后处理，报告回原边界名。全角度下界须为正，参考点全弧下界至少 0.30 米，目标至少 0.50 米。条件高度下界仅报告。起始 ±15° 三号柱首返回须在 1.70–2.70 米，弧末五点至少一处可确认其左侧射束 ≤2.20 米。主算用原生几何接口，冷审用独立解析求交。任一门失败保留并关闭，条件证书不回开失败的固定根。 [静态净空](../chassis_oriented_circle_clearance/FINDINGS.md) · [扩展场界](../west_extension_boundary_audit/FINDINGS.md)

2026-12-07 核阅 LaValle 的后轴曲率约束、Eberly 的定向盒坐标转换和 Lynch 与 Park 的空间坐标串联运动学。弧线只服务离线筛查，未将曲率模型或地图提供给原策略。 [后轴曲率](https://lavalle.pl/planning/node821.html) · [定向盒](https://www.geometrictools.com/Documentation/DistancePointParallelogram.pdf) · [串联运动学](https://modernrobotics.northwestern.edu/nu-gm-book-resource/4-1-1-product-of-exponentials-formula-in-the-space-frame/)

CPU14／15 单核单线程 CPU-only，含 SMT 连续隔离 30 秒，合计 8 GiB 零 Swap。准入 120 秒，主冷各 85 秒，科学墙钟 240 秒，读回 150 秒，新增 2 MiB、单件 192 KiB。零初始化、完整原生、物理、前向、采样、优化器或验收。通过后下一块单独登记真实零步。
