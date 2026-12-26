# T1176 唯一登记下的零读取接续

原 [登记](../../../runs/t817_direction_control/t1176_goal_frame/REGISTRATION.json) 指纹 8c67ecdc35d3aa08ad04db88a0474ef3bf3ea3c542f0b946f0b96a4c0839048e。[失败原件](../../../runs/t817_direction_control/t1176_goal_frame/FAILURE_1797738392852043710.json)、首次 INDEPENDENT_START、源码和[原协议](T1176_GOAL_FRAME_PROTOCOL.md)原样保留。首次子进程 stderr 为 t1176_cold.py 第 95 行 out=start('INDEPENDENT') 抛出 UnboundLocalError: local variable 'start' referenced before assignment。父记录只含 CalledProcessError，本条摘录自终端。run 内后段的 start,axis 使入口名字被绑定为尚未赋值的局部变量。目录只有三件，未写独审 IDENTITY，入口在进入 start 前失败。合成调用、轨迹读取、预测和评分均为零。登记父 PID 378030/startticks 24429174 须退出。首次子进程由 subprocess.run 等待回收，未存 PID/startticks，不能称逐个直接核过。

遵守一次科学计算与原总量，仅新文件更名局部坐标 start 为 origin。实名检查与原文件差异。接续管理器须在原目录五锁下逐项核三原件和原清单，独占 CONTINUATION.json 后仅发未进入的独审、主算和比较各一次。再次失败即停，保留全部原件。独审入口合计最多 149 s 新执行（首次用时不足 1 s），其余各 ≤150 s。首个启动标志保留，另用 INDEPENDENT_RESUME_START。禁新任务号、重登记、采集、训练、解码其他分区或放宽任何诊断门。收口只接受上述唯一已知且经哈希固定的入口故障，核全部补充文件，并报告进程次数与科学调用。
