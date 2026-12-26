# 北界外早见内侧矩形固定右弧的静态资格

唯一候选从原北界外向东，起步即有右侧目标方位及弯道内侧矮矩形。沿已核后轴偏置的固定右弧核可行性，保持原目标半径、物理时钟和原生控制；仅扩北界并水平移位四号矩形。合法早段档案的同历史转向差多数指向偏左，东界双柱场景在右柱进入连续近距观测之前两臂已右偏。固定几何问偏右命令是否在另一独立布局中更易耗尽内侧净空。已有差值及左右首包响应仅供提出假设，闭环哪一端更好仍由两冻结端点决定。 [固定根](ROOT.json) · [双柱时序](../east_extension_contact_geometry/FINDINGS.md) · [原左右目标响应](../first_goal_response/FINDINGS.md) · [早段差值](../early_endpoint_commands/FINDINGS.md)

先核 42 条许可折线、登记过的关闭根起终点及 26 项既有验收身份元数据。对应旧起点和旧目标至少各相距 0.65 米，关键段连续距离下界至少 0.65 米。四个预设早段点在相对右方 15° 至 80° 范围中至少三个读到四号矩形的 2.20 米内首返回，且起始点必须命中。参考点整弧最小净空至少 0.30 米，目标至少 0.50 米。弧上核 26 项全角度几何、21 项障碍和四场界，扣弧间与 1 厘米工程余量。只有已证姿态域允许对障碍依高度过滤，并扣倾角造成的平面偏移。四场界始终保持全几何。固定候选任何一门未过即收尾。本块仅静态筛选，通过才独立登记本根原生零步。 [高度证书](../arm_drive_height_domain/FINDINGS.md) · [逐几何界](../vehicle_articulated_bounds/FINDINGS.md)

2026-12-07 核查 LaValle 恒曲率构造、Eberly 点与定向盒距离、BARN 作者基准摘要和 ICRA 2026 报告摘要。这里沿用 Stage 的实际轴距与几何，名义弧只用于离线筛查，冻结控制只取得原局部观测。未引入 BARN 车辆、地图、路线或代码。 [后轴曲率](https://lavalle.pl/planning/node821.html) · [定向盒](https://www.geometrictools.com/Documentation/DistancePointParallelogram.pdf) · [BARN](https://www.cs.utexas.edu/~xiao/Research/BARN/BARN.html) · [2026 报告](https://people.cs.gmu.edu/~xxiao2/papers/barn26_report.pdf)

CPU14／15 各单线程 CPU-only，含 SMT 连续隔离 30 秒，合计 8 GiB 零 Swap。准入 120 秒、主冷各 85 秒、总科学墙钟 240 秒、备份 150 秒。新增 2 MiB、单件 192 KiB。零初始化、完整回合、原生物理、模型前向、采样、更新或验收。
