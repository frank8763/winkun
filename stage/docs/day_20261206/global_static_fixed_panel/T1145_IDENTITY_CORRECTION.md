# T1145　退出身份栏更正及封存接续

原封存后的只读退出核对在遍历 retired 字段时出现 ValueError，前两项为长度 17 的字符列表。原[封存程序](../../../experiments/t817_direction_control/t1145_seal.py)第 20 行已经核过各阶段 PID 与 startticks，第 50 行在检查动作对子时复用了局部变量 ids，导致第 62 行返回最后一对轨迹编号。原 [CLOSE_PLAN](../../../runs/t817_direction_control/t1145_hazard/CLOSE_PLAN.json) 和[首版读回](../../../runs/t817_direction_control/t1145_hazard/LOCAL_READBACK.json) 的 retired 字段失效，禁止作为下一轮身份入口。保留原字节和[首版收据](../../../runs/t817_direction_control/t1145_hazard/RECEIPT.sha256)。报告中的 138 个历史进程身份来自登记表，与错误字段分开。

本次只补封存元数据。先锁定首版 2233 项、原登记、首版收据、原状态、故障说明和两份更正代码。登记、独审、收尾各一次，各 120 秒，仍在 T1145 原 32 MiB 限额内。用原登记、主路开始及结束、独审开始及结束、收尾计划和首版读回七份原始记录的顶层 pid、ticks 重建五个退出身份。独立程序不依赖原收尾逻辑，另核同阶段开始结束一致性、顺序、进程实际退出和 SHA-256。补入更正登记与独审身份，补封自身的身份在顶层另列，结束后另行只读核验。保留全部历史记录，状态只追加置顶说明。管理核 14、Stage 双写锁、原生锁和资源隔离不变。无数值实验、策略查询、拟合、物理步、GPU 作业或参数更新。远端未核。

后续直接核[更正收据](../../../runs/t817_direction_control/t1145_hazard/RECEIPT_R1.sha256)、[更正读回](../../../runs/t817_direction_control/t1145_hazard/LOCAL_READBACK_R1.json)、[全量清单](../../../runs/t817_direction_control/t1145_hazard/SHA256_R1.txt)及[退出身份独审](../../../runs/t817_direction_control/t1145_hazard/IDENTITY_AUDIT.json)。[科学报告](T1145_HAZARD_REPORT.md)和[科学独审](../../../runs/t817_direction_control/t1145_hazard/INDEPENDENT.json)不变。Actor NO-GO。
