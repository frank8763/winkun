# T1121 共同错误原始回报项归因

只读 T1099 R2 DEVELOPMENT 的冻结预测、T1098 `decision_index=5` manifest 和每条原始 `ticks.jsonl.gz`。逐条重放第 501 步至终止的十项 `terms`，核对 `dev.json` 的 `components`。只保留 T1120 中 direct 与 split 同时排序错误的配对，按同终局/终局分化、二维动作距离和驱动差分层。

本轮报告 `term_0` 到 `term_9` 的逐项绝对差与带符号差。名称按 T1097 原始记录器和冻结环境源码的 TERMS 顺序核对为 `progress`, `heading_motion`, `distance`, `step`, `success`, `collision`, `proximity`, `smoothness`, `near_goal_speed`, `stalled`。不会改变奖励，不重新拟合、不扫参、不使用固定反事实、不启动 Actor。结果只解释误排序来源，不能把某一项事后重加权为策略收益。

管理核 14，Stage 写锁，零物理、零优化器、零参数更新，最多 180 s、4 MiB。第二进程从原始日志重新分组，并逐项比较主结果。远端不核。
