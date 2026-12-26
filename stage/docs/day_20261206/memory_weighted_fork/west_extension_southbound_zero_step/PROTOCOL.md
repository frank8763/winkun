# 西带北段南向训练候选的原生零步资格

仅在固定南向候选的全角度静态证书通过后登记启动。复用已审矩形重置入口和原 Stage 中性载体，在任何原生控制前设场界西 −9、东 7、南北 ±7 米，固定实际起点、目标、姿态和 34,697 步时钟。三号柱只在模型副本中按固定坐标平移，重建世界 BVH 并逐项核对其余 20 障碍，原场几何和已关闭根只作身份查阅。 [静态合同](../west_extension_southbound/PROTOCOL.md) · [原生重置入口](../west_extension_reset_contract/FINDINGS.md)

主算和冷审各一次真实工厂零步，保存完整积分和 120 维首包。比较平移前后原积分、位姿、目标和原生钟，核新场模型哈希、四侧几何身份、来源排重、验收仅身份元数据、实际无接触和 26 项全车初态与场界的差。原生实测射线与既有解析或原生几何接口逐束匹配。指定的静态首射束必须仍来自三号柱，误差不超过 2 微米。两角色输出逐字节一致才允许另锁完整冻结端点。 [零步接口](https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html#mj-forward) · [世界几何](https://mujoco.readthedocs.io/en/stable/XMLreference.html#body-geom)

CPU14／15 各单核单线程 CPU-only，含 SMT 连续隔离 30 秒，合计 8 GiB 零 Swap。准入 120 秒、主审各 85 秒、科学墙钟 240 秒、备份 150 秒，新增上限 2 MiB、单件 192 KiB。零完整原生、物理、前向、采样、更新及验收。几何、接触、角色、首包或时钟不合即关闭。
