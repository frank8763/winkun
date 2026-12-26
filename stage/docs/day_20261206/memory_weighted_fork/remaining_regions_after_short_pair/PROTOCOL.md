# 东西向 2.40 米候选结案后的排重

以已核 96 条轨迹、20,991 个覆盖盒和 72 个关闭身份为基线。复核东向固定端点的全原件远端读回、两份一致的独审结果和进程退出。仅追加两条完整碰撞轨迹，T501 的 28,773 步生成 288 盒，T786 的 28,503 步生成 286 盒。每盒包含每 100 步持有内的全部采样及该持有前的共享点。核实采样时钟、真实碰撞旗标和原始轨迹 SHA。

加入东西两根的起点、目标及反向身份。西根关闭于离线全车净空门，留存本地关闭记录及审核哈希。东根关闭于双碰撞端点。西根没有原生覆盖盒。双角色分别复算原覆盖及新盒，输出四分卷和索引逐字节一致。已有筛查分母和终局资格各自保留。零初始化、物理步、策略前向和优化器调用。本轮止于排重。 [东端点读回](../short_eastbound_tandem_post_box_endpoints/BACKUP_READBACK_RECEIPT.json) · [西根关闭](../short_westbound_wall_release/CLOSED_ROOT.json) · [基线排重](../remaining_regions_after_north_three_posts/OFFLINE_REVIEW.json)

CPU14／15 各单线程、CPU-only、连续 30 秒 SMT 隔离、8 GiB 零 Swap、现行磁盘门。准入 120 秒、各角色 85 秒、总限 240 秒。原件与归档至多 2 MiB，单件至多 192 KiB。第二卷准入 40 秒、传输和全件及索引读回 150 秒。下一筛查沿用 0.125 米整格外扩、0.65 米分离和 0.30 米全车场界门。 [覆盖盒方法](../remaining_regions_after_north_three_posts/PROTOCOL.md)
