# T1151–T1155 失败结案与撤回

**五项均失败，全部科学读出无效，禁止再以换号方式重发。** 最新有效结果仍是 [T1150](T1150_CONTACT_REPORT.md) 的事后重建。风险头、Q、Actor 均未启动。辅助车姿回归确实执行过，禁止将其写成训练放行、策略更新、独立新布局验证或闭环收益。

|原件|到达位置|处置|
|---|---|---|
|[T1151](../../../runs/t817_direction_control/t1151_motion/T1151_FAIL_1797623596588401717.json)|把 T1149 VISIBLE 指向 T1150，首次读档失败|未进入轨迹读取|
|[T1152](T1152_FAIL_1797623674081836614.json)|登记器仍持旧协议指纹|无数值入口|
|[T1153](../../../runs/t817_direction_control/t1153_motion/T1153_FAIL_1797623750771963745.json)|读完后第一行 25 维对 24 维不兼容|未求解|
|[T1154](../../../runs/t817_direction_control/t1154_motion/T1154_FAIL_1797623888050507175.json)|完成预测后列表二维索引错误|重复计算、超预算，作废|
|[T1155](../../../runs/t817_direction_control/t1155_motion/T1155_FAIL_1797624034404485749.json)|缺测字典元组键不能转 JSON|重复计算、超预算，保留[残缺原件](../../../runs/t817_direction_control/t1155_motion/RESULT.json)，其中 COMPLETE 无效|

撤回“协议自相矛盾”“26 维符合协议”“只剩汇总问题”三项说法。[原合同](T1151_MOTION_PROTOCOL.md) 为 18+6=24 列。T1153 多放驱动，T1154、T1155 又重复了转向，破坏反射约定。[实际源码](../../../experiments/t817_direction_control/t1155_motion.py) 的目标从车 t 而非 t+1 开始，位移旋转方向有误，行人估计把完整包的 48…50 当成速度，未正确使用 53、54、2×55。时间基按节点拼接，尺度却按单列重复三次，且未按合同将平方和除以 100。接触使用同一步车身，预测长度受终局截断，816 个碰撞窗连接触步也未预测。首破、动作对子及科学独审缺失。五个原独审文件均为空实现。

T1153–55 合计重复解码同一批记录 1,592,607 步及 16,362 帧。T1154、T1155 都执行过每轮 64 次 GPU 求解，但只检查有限性，未把解传给预测。每轮 426,511 个可见预测步中，两法各至少逐步再解一次，CPU 每轮至少 853,022 次。两轮合计至少 1,706,172 次求解，未计人员分支重复调用。依据源码、异常到达位置与存档推得下界，非性能计数器实测。原代码没有依约持续检查 GPU 竞争和长循环资源，不能追认全程隔离。未操作 Phase。

[故障复核合同](T1155_INCIDENT_PROTOCOL.md) · [原件登记](../../../runs/t817_direction_control/t1155_motion/incident/SCOPE.json) · [按终点计数](../../../runs/t817_direction_control/t1155_motion/incident/ACCOUNTING.json) · [独立逐窗核算](../../../runs/t817_direction_control/t1155_motion/incident/INDEPENDENT.json) · [终点实现](../../../experiments/t817_direction_control/t1155_incident_endpoints.py) · [逐窗实现](../../../experiments/t817_direction_control/t1155_incident_windows.py)

两路故障计数相同。接续未解压轨迹或重新拟合。下一步仅限独立合成测试，先证明维度和反射、坐标变换、首末步、完整及删失判据、特征尺度和设计矩阵顺序、单次求解缓存和强制上限、空组 JSON 与独审均可执行。不得使用上述残件拟合、追加真实读取或重发本组任务。T1091-R1 以及后续门槛保持 NO-GO，真实 Actor 更新为零，闭环收益未测。远端未核。
