# 后人晚变速的接续

以最新 RESEARCH_STATUS 为准。[T1047 勘误](T1047_CORRECTION.md)取代旧历史差。T1048 已通过 dry，入口仅一次 stage-t1048-factor，禁止补发。先核 systemctl --user、登记、目录、写锁、PID/startticks。若服务、准备进程或写锁存在，仅查进度，不能并发写。服务自行做到物理冷审和逐件读回。未固化 T1049 预测不可预览 T1048 结局、步数、聚合、逐例或含结果的日志。读取时仅用独审程序自动校验身份、SHA 和成功状态。若失败，保留收据和原件，不重发。

T1049 按 [锁定方案](T1048_FACTOR_PROTOCOL.md)，T1048 登记含 t1049_update.py 的 SHA。独审复用 t1035_audit 的 loc、observation_only、read_one、prefixes，重定向 H、OUT、REG、s.pilot.AUTH/OUT 和 clone_read。先检查 T1048 58 进程和服务已退。离线先登记，完成双路观测和双路预测落盘及校验，再独立读取真值、首终止和前缀。T1049 不重拟合。尚无离线登记时按最新状态检查代码，不得并发提交。上轮 T1045 的统计漏掉历史拒绝，不能直接沿用。所有结论须另作标量复算、图文、逐件 SHA 读回。
