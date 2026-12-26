# T1189　汇总写出故障及同号接续

[原登记](../../../runs/t817_direction_control/t1189_half_wheel_pose/REGISTRATION.json)和[补充协议](T1189_PRELAUNCH_ADDENDUM.md)保留。四个封存阶段、独审及主算各完成一次。首次 RESULT 进程 PID 416347、startticks 25327250，在逐件比较与汇总后进入 finish，进程身份 ticks 和日志行数 ticks 重名，未创建 RESULT.json。[父进程故障原件](../../../runs/t817_direction_control/t1189_half_wheel_pose/FAILURE_1797747373128984084.json)只含子进程退出码，子进程终端回显原文如下。

```text
Traceback (most recent call last):
  File "/home/linghu/Documents/Codex/2026-10-30/new-chat/winkun/stage/experiments/t817_direction_control/t1189_reconcile.py", line 105, in <module>
    if __name__=='__main__':run()
  File "/home/linghu/Documents/Codex/2026-10-30/new-chat/winkun/stage/experiments/t817_direction_control/t1189_reconcile.py", line 98, in run
    finish(out,'RESULT','WHEEL_IDENTITY_AUDITED_ACTOR_NO_GO',physics=0,policy_queries=0,
  File "/home/linghu/Documents/Codex/2026-10-30/new-chat/winkun/stage/experiments/t817_direction_control/t1178_control.py", line 191, in finish
    put(out/(role+'.json'),dict(**BASE,**who(),role=role,status=status,registration=os.environ['STAGE_REG_HASH'],
TypeError: dict() got multiple values for keyword argument 'ticks'
```

首次比较记 FAILED，内存统计未落盘。锁定全部 26 件和旧源码、原状态及五锁，确认原进程全退后，单次另登记文件恢复。只用既有 JSON 逐值核回、依据原 summarize 函数恢复两路分组表、保留原病例字段，日志行数独立命名为 log_rows。四个预测数组按封存摘要与同一来源逐字节一致性核回，不重启原比较入口，不重新解码步日志，不重做独审、主算、预测或物理计算。恢复增加一次表格汇总与一致性复核，单独记账，≤140 秒，仍计入 128 MiB。若再失败原样保留。仅在首次故障文件名、摘要及身份完全匹配的本任务目录封存，失败原件和接续都入清单。全部科学阈值不动。远端未核。
