# 南界外八号矩形固定根的 Stage 原生零步

沿用已经冷审的唯一南界外训练根、名义场界、目标、场景来源和初始朝向。原 Stage 的矩形场界工厂只在本入口传入南界 −9 米，沿用原控制、积分和局部观测。加载同一参考场景后只平移八号矩形，不改变尺寸、姿态、接触掩码或车辆积分初态。保留新模型、积分、初始 120 维首包和目标哈希，后续两冻结分支必须逐项匹配。两角色独立加载、分别读取射线与姿态域，以已知的 38 条许可训练轨迹及 26 个验收身份元数据进行排重。 [固定根和静态证据](../south_extension_rect8_eastbound/FINDINGS.md) · [旧矩形场界工厂](../west_extension_reset_contract/FINDINGS.md)

主算检查矩形的静态碰撞树从原叶节点向根包络新位置，冷审按每个祖先的孩子节点边界核对。各角色另用两份独立 scratch 数据，在同一南界外位置固定底盘 z=0.18 米，查四轮地面接触，随后独立将车置于矩形中心并核实际车体接触。scratch 不执行时间积分或触碰真实重置。真实零步要求初始无障碍接触、四场界全车占据为正、底盘及全部关节在已登记姿态域内，核 48 束原生回波和目标字段，首返回须吻合静态登记。任一门失败保持原重置、日志及失败，停止进入冻结对照。 [条件高度](../arm_drive_height_domain/FINDINGS.md) · [截停](../drive_domain_stop_contract/FINDINGS.md)

2026-12-07 核查 MuJoCo 的前向计算和静态几何射线接口。本块只使用零时间前向和原始观测接口，闭环连续姿态及接触仍要逐原生物理步验证。 [前向接口](https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html#mj-forward) · [射线接口](https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html#mj-ray)

CPU14／15 各单线程 CPU-only，含 SMT 连续隔离 30 秒，合计 8 GiB 零 Swap。准入 120 秒，主冷各 85 秒，科学墙钟 240 秒、读回 150 秒。新增 2 MiB、单件 192 KiB，各一次固定原生零步和两次 scratch 前向。零完整回合、真实物理步、策略前向、采样、优化器或验收。
