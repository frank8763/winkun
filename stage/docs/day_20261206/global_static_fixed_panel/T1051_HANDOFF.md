# T1051–T1052　后人减速与加速的接续

[事前协议](T1051_FACTOR_PROTOCOL.md) · [依据](T1051_FACTOR_SOURCES.md) · [源锁](T1051_PRELAUNCH.sha256) · [上批结果](T1049_RESPONSE_RESULTS.md) · [机制核验](T1050_ATTRIBUTION_RESULTS.md)

T1051 物理 dry 已通过，34,582 个钉住的输入，唯一物理单元 stage-t1051-factor。唯一等待链 stage-t1051-handoff 等物理单元退出、收据存在、独审通过、58 个进程与服务退出、资源放行后仅提交一次 stage-t1052-response。T1052 在 prepare 内复读输入、全部物理成员和留量后才会单独登记。任何单元、准备进程、登记、目录或写锁已存在就只接续，不补发。已有物理结果时也须先看等待链和独审。任一故障保留，不重启。

**预测未封存前不得看结局、步数、真值、日志尾或轨迹内容。** 只看 systemctl --user show、START/END 是否完成、PID/startticks、写锁、CPU 同胞、内存、GPU 状态和 FAIL* 标记。预测须已产生 FORECAST.json、forecast/END.json，散列与 forecast/RESULT.json 一致且早于 read/START.json。物理和离线服务分别结束、stage/runs/t817_direction_control 下 t1051_factor 和 t1052_response 的 LOCAL_READBACK.json 均生成且复读通过，58+40 个阶段及工人和服务 PID/startticks 均退，才做报告。

在新路径另写 T1052 图文和英文稿，勿直接重用带 T1049 结论的报告。matrix/RESULT.json 和 scalar/RESULT.json 的 balanced 内有两问结果，第一问在原 11 门外增加双侧改善及平衡支持。第二问截零并用 T1034 旧批最大高估作留量 7.956697238544488 毫米。第一问原更新、第二问投影及扣留量分开，投影单独的放行等于原更新。必须列出后人真实加减速、左右、非平与平局、U/A 分别保留误放及逐例得失和真实前后碰。零分母不作结论。门槛失败据实保留。图文需另做 SHA-256 清单、链接、数字和图目检。报告后置顶再分流。仅空闲健康 GPU 做交叉核验，查询异常就用 CPU，不重置设备。每 20 分钟继续，用户明确停止之前早晨也不停。
