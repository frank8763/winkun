# 已归档前缀核验的持有摘要格式恢复

初次主算遇到逐持有摘要维度判断错误，因而没有查询和冷审结果。档案数组头确认三份 `hold_hash` 均为 `(决策数, 32)` 的 `uint8` 数组。唯一恢复只修正真实输入字段校验，沿用原三份、决策 55、原起点与目标、时钟、查询序列化和终局判据。原实现、退出与缺测收据保留。 [初次协议](../archived_prefix_ingestion/PROTOCOL.md) · [初次结果](../archived_prefix_ingestion/FINDINGS.md)

主审各 60 秒、初等 120 秒、总墙钟 420 秒、备份读回 120 秒。新增 1 MiB、单文件 128 KiB，CPU14 单线程 CPU-only、SMT 连续隔离 30 秒、8 GiB、零 Swap。零新增原生、物理、模型前向和优化器。检查失败即归档实际状态。 [输入身份依据](../north_suffix/PROTOCOL.md)
