# 2026-11-26 核心证据

| 模型 | 旧403安全 | 新174安全 | 新174碰撞 | 解释 |
|---|---:|---:|---:|---|
| B0 | 392 | 92 | 41 | T694 frozen GRU64/parent plus 20198-parameter MLP head |
| T703_same_policy_composite | 403 | 77 | 53 | fixed projected 1737 centers; 157684 added bytes +2621976 shared parent; not MLP head |
| T721_GAE | 177 | 19 | 45 | same 20198-parameter head; body/GRU frozen |
| T721_MC | 299 | 101 | 56 | same 20198-parameter head; body/GRU frozen |
| T724 | 381 | 75 | 48 | same 20198-parameter head; body/GRU frozen |
| T726 | 309 | 91 | 40 | same 20198-parameter head; body/GRU frozen |
| T727 | 366 | 65 | 58 | same 20198-parameter head; body/GRU frozen |
| T729_safe_terminal_target | 363 | 缺测 | 缺测 | same 20198-parameter head; body/GRU frozen |
| T729_sigma_annealing | 368 | 89 | 41 | same 20198-parameter head; body/GRU frozen |
| T732 | 0 | 0 | 90 | from-scratch full 32258-parameter MLP; NO recurrent model |
| T734 | 缺测/未安排 | 0 | 0 | from-scratch full 32258-parameter MLP; NO recurrent model |

数值来自最终审计元数据；完整来源与SHA在stage/runs/review_20261126。T703是同一policy互补任务面板合并，不是跨policy拼成功。T732/T734从零旧能力未建立，不能当遗忘比较。T729安全目标臂缺测保持缺测。全部是已曝光同图任务；没有训练种子复现或未知地图结论。
