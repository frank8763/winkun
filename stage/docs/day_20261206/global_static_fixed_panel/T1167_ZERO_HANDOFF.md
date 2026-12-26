# T1167 已登记零步预检接续

登记 SHA-256 00dc1f9f94b7a6d6c9f7f187ab47ed6eae9ffb97cb68fd956a6806eb1226697e。管理器写首个 spawn 日志时缺 json 导入，finally 回收了子进程，首个工位没有留下 PID/startticks 记录，不能声称已直接核对该 PID。[故障原件](../../../runs/t817_direction_control/t1167_train_capture/FAILURE_1797735870554847203.json) 保留。原工位入口先独占写 IDENTITY 才能调重置或策略。目录只有 START 和两个空日志，严格说明 0 次重置、0 查询、0 积分。父进程 PID/startticks 退出，现场无服务和锁占用。保留旧代码与日志，不重登记。接续只补管理器 json 导入和单独的首工位管理日志名，用同一工位函数、原 zero 截止、同一份表与原预算完成未执行部分。独占 CONTINUATION 后禁止再次进入。实际进程拉起尝试与真正调用数分报。原[科学协议](T1167_TRAIN_CAPTURE_PROTOCOL.md)不变。
