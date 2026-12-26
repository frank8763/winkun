# T902 零步入口恢复

原入口在第一份任务卡建立前的渲染器断言处停止，0 项复位通过、0 次原生任务、0 物理步。原始脚本、启动记录、失败说明和日志保留于 [首次入口](../../../runs/t817_direction_control/memory_weighted_fork/t902_factor_reset/STOP_RECORD.json)。独立默认设备 EGL 探针退出异常，沿用 Stage 的无窗口 Mesa 探针通过。

仅恢复一次未消费的 12 项零步复位，使用新目录 t902_factor_reset_recovery。进程导入前限定软件渲染，保留 Stage 原有 llvmpipe 与 Mesa 断言。核对首次入口退出和不存在正式登记，复核 T901 读回及全部卡片。再次失败即停。通过后依[原协议](T901_ABLATION_PROTOCOL.md)顺序执行 D、E，正式复位逐份比对，任务、判据与预算均不变。
