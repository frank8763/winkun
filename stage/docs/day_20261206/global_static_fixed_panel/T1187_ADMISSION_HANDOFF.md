# T1187　首次资源准入被拒，尚未登记或计算

[原协议](T1187_SEGMENT_GEOMETRY_PROTOCOL.md)不变。首次入口 2026-12-20 13:40:34 +08:00 在 t1178_control.launch 的 initial=health() 退出，未到 out.mkdir()、freeze 或写 REGISTRATION。退出码 1。五锁已释放。核无 t1187* 运行目录，无阶段 START 或科学结果，独审、主算、比较均为零次。下方为此次终端回显留存。

```text
2026-12-20T13:40:34+08:00
Traceback (most recent call last):
  File "/home/linghu/Documents/Codex/2026-10-30/new-chat/winkun/stage/experiments/t817_direction_control/t1187_register.py", line 39, in <module>
    launch('T1187','t1187_segment_geometry',P,S0,freeze,[['INDEPENDENT','t1187_cold.py'],['MAIN','t1187_main.py'],['RESULT','t1187_compare.py']],
  File "/home/linghu/Documents/Codex/2026-10-30/new-chat/winkun/stage/experiments/t817_direction_control/t1178_control.py", line 120, in launch
    initial=health()
  File "/home/linghu/Documents/Codex/2026-10-30/new-chat/winkun/stage/experiments/t817_direction_control/t1178_control.py", line 83, in health
    try:return admission()
  File "/home/linghu/Documents/Codex/2026-10-30/new-chat/winkun/stage/experiments/t817_direction_control/t1178_control.py", line 67, in admission
    other = isolation.require_available()
  File "/home/linghu/Documents/Codex/2026-10-30/new-chat/winkun/stage/experiments/retention_memory/resource_isolation.py", line 53, in require_available
    if value['overlap']: raise RuntimeError('Other research line overlaps Stage physical cores')
RuntimeError: Other research line overlaps Stage physical cores
```

只读资源元数据复核见 PID 408341、startticks 25113296，允许核覆盖 Stage 8–15、24–31。首次冲突短暂消失后再次出现，13:42:53 查见 PID 408838、408850 的允许核也与 Stage 重合。只让 Stage，不操作其他研究线。此处 PID 用于标识后续复核时刻，不据此断言首次冲突的具体进程。

同号仅在资源重新满足原准入条件、源散列与状态未变、五锁可独占且无任何运行目录时继续尚未开始的登记。登记时将本交接一并纳入固定清单。原四份源码及门槛、时间、样本数、各阶段单次上限不改。若已有目录，只接续已有证据。远端未核。
