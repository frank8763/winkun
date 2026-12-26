# T1037–T1038 夜间接续

[协议](T1037_FACTOR_PROTOCOL.md)和[已有结论](T1036_DIAGNOSTIC_RESULTS.md)。T1034、T1035、T1036 均已封存。T1037 启动前先核服务、登记和物理目录，三者有其一就只接续。物理服务 stage-t1037-factor，自行运行到 close，无下游链。禁止重复启动。若 active，先 journalctl --user -u stage-t1037-factor 查看 PASS、失败和进度，仅准备内存草稿，不能同时写。以 T1037_FACTOR_AUTHORIZATION.json 的 service_pid 与 service_ticks 核现场。不许在预测落盘前查看新组结局。T1037 的 LOCAL_READBACK、58 条 START、服务退出通过后，再登记一次 T1038。

代码在 stage/experiments/t817_direction_control。t1038_readout.py 已随物理登记锁定，不得改，原比较读出调用 t1035_risk 与 t1035_evidence/FROZEN.json。T1038 仍需单独实现独审入口、汇总及标量复核。建议基于 t1035_audit.py 在新文件适配，移除 training、train_read、fit 和复制短窗的要求，保留 read_one、前缀、原件、命令、身份、终止与修复过的分段计分。对应 H 为 t1037_factor，OUT 为新建 t1038_evidence。新物理角色顺序和 C、B、A、U 路径同 T1034，matched 仅验证 B，不再有 clone_steps，aux_steps=0。读取 FROZEN 只核实 SHA 139cb2c7294bd7df1b88fe1f575c0ea61b25b6f16f8af5fe1c25cc1fb6a9a6fe，独审中先锁预测再读结局。T1035 的 s.pilot.OUT 和 AUTH 是全局对象，必须重定向到新目录，勿写入任何旧目录。GPU 空闲才核对重抽。完成后继续有依据的下一轮，改动收益与证据不足分开报告。
