# 西南外带南向双侧早见、开放末段的固定静态资格

北侧双北界的两臂在 0.65 米内接近后仍将目标开到车头侧后方。以成功档对正区段作比较，本次固定西南南向双侧障碍均提前通过，目标前 1.30 米至后 1.50 米留横向 ±0.55 米连续全车空间。两侧障碍须在该区间之前与车尾纵向分离。若实际轨迹仍在近带丢失对正或退离，开放的名义末段空间不足以避免该现象。此布局同时改变障碍时序与空间，端点只报告冻结闭环结果。 [双北界复核](../north_apron_eastbound_right_then_left_posts_endpoints/TERMINAL_READBACK.md) · [成功末段](../successful_terminal_capture_preparation/FINDINGS.md)

固定点来自有界只读几何预筛：四个轴向、0.50 米间隔，四个既有扩展场界及同一障碍放置公式。训练谱系、坐标、目标和种子锁在 ROOT.json。本块仅核该点。原 68 条路线加北侧两条截停档，共 70 条。新增截停轨迹按原场界、时钟及 SHA 核验，以每 100 步含首尾的包络只作排重。连续路线两关键段、起点与目标分别按至少 0.65 米门。闭根和许可验收身份按原排重规则检查。用 26 项关节包络和既有 1° 倾斜垫量逐障碍核名义段及末段，场界、参考线、目标各至少 0.30／0.30／0.50 米。两移位形状与其余障碍及场界须正分离，末段须有正全车净空。

使用真实前 0.48 米、高 0.36 米的原 48 束及两侧 15–80°、2.20 米首返回条件。两障碍各须首探可见且四早探至少三次首返回，两个晚探均退离近距侧束门。保存六探 288 束。主算 MuJoCo 几何函数、冷审解析求交，结果逐字节一致。各门失败就关闭固定根。

查 Coulter 的车体目标几何、Nav2 RPP 论文摘要及作者末段减速实现、Simchowitz 等连续动作反馈反例。这里只采用车体目标偏角与进度的离线度量，RPP 的路径、地图和控制规则均不进入冻结 Actor。 [Coulter 报告](https://publications.ri.cmu.edu/storage/publications/pub_files/pub3/coulter_r_craig_1992_1/coulter_r_craig_1992_1.pdf) · [RPP 作者实现](https://api.nav2.org/nav2-humble/html/regulated__pure__pursuit__controller_8cpp_source.html) · [连续反馈反例](https://proceedings.mlr.press/v291/simchowitz25a.html)

CPU14／15 各一隔离物理核单线程、CPU-only。含 SMT 连续 30 秒准入，准入 120 秒、角色 85 秒、科学总限 240 秒。8 GiB、零 Swap、runs 9.95 GiB 加 128 MiB 预留、空盘大于 40 GiB。整块含归档各 2 MiB、单件 192 KiB。远端准入 40 秒、逐成员及索引读回限 150 秒。零初始化、原生回合、物理、前向、采样、训练及验收。
