# T877 论文轨迹图独立冷审通过

原 T875 轨迹图右上子标题裁切，T876 用同一采样点表重新排版并核对四个标题边界。T876 原冷审因核重叠删失，八件原件与失败日志均归档。T877 仅重建冷审两种图文件，与 T876 SVG、300 dpi PNG 逐字节一致。复用 T875 已审核的分离两图。零新增模型、轨迹、物理、优化器。 [T875 初版](../t875_narrow_coverage_figures/FINDINGS.md) · [T876 原缺测](../t876_trajectory_title_layout_repair/FINDINGS.md) · [T877 执行](EXECUTION.json)

| 论文图 | SVG | 300 dpi PNG | 归档与恢复索引 |
|---|---|---|---|
| 修订轨迹 | [main_trajectories.svg](../../../runs/t817_direction_control/t876_trajectory_title_layout_repair/main_trajectories.svg) | [main_trajectories.png](../../../runs/t817_direction_control/t876_trajectory_title_layout_repair/main_trajectories.png) | [T876 读回](../t876_trajectory_title_layout_repair/BACKUP_READBACK_RECEIPT.json) · [T877 冷审读回](BACKUP_READBACK_RECEIPT.json) |
| 轨迹分离 | [main_separation.svg](../../../runs/t817_direction_control/t875_narrow_coverage_figures/main_separation.svg) | [main_separation.png](../../../runs/t817_direction_control/t875_narrow_coverage_figures/main_separation.png) | [T875 读回](../t875_narrow_coverage_figures/BACKUP_READBACK_RECEIPT.json) |

T877 六件原件共 404,552 字节及恢复索引完整远端读回。第一次收尾检查错误地要求成功退出的临时 unit 仍暴露 InvocationID。已从启动收据与 systemd 日志核对同一 invocation，并复核 supervisor 与冷审 PID 和 startticks 已退出，未重跑冷审。 [第一次收尾](FIRST_CLOSEOUT_ATTEMPT.json) · [退出核验](EXIT_IDENTITIES.json) · [远端提交](REMOTE_HEAD.json)

图比较已记录的有限轨迹，分离曲线截于两臂共同观测时段，图形不用于判断因果。科学下一步是精确同时点的单一中心对照。 [T874 轨迹口径](../t874_narrow_outcome_trace_comparison/FINDINGS.md) · [T878 协议](../t878_exact_time_center_finite_step/PROTOCOL.md)
