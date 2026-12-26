# 位姿分解原入口在 CPU 亲和性检查时退出

服务设置了 CPU14 的允许范围，启动命令没有显式绑定进程，监督器的实际亲和性检查失败。主算和冷审均未入场，四种位姿组合缺测，零新增原生、物理或优化器。监督 PID 与服务调用及日志一致，退出前未取得 startticks，退出后登记 PID 已消失。7 件原件 19,915 字节及索引完成远端读回。唯一恢复在命令入口显式绑 CPU14，保留原科学截止。 [执行](EXECUTION.json) · [备份核验](BACKUP_READBACK_RECEIPT.json) · [恢复合同](../north_suffix_ray_pose_components_affinity_recovery/PROTOCOL.md)
