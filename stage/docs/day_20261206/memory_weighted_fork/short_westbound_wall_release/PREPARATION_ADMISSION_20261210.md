# 西向 2.40 米提名前置准入记录

12 月 10 日首轮为固定的西向 2.40 米代表点准备了唯一候选布局和复算入口。归档输入、独立训练身份、障碍拓扑、全车净空和 48 束早见均以正式执行结果为准。 [提名合同](PROTOCOL.md) · [入口](../../../../experiments/t817_direction_control/memory_weighted_short_westbound_wall_release.py)

一次离线准备作用域 `stage-short-westbound-wall-release-preparation.scope` 按原 CPU14、单线程、8 GiB 零 Swap 合同启动。120 秒准入窗口未取得连续 30 秒 SMT 隔离，入口以 `TimeoutError: No continuously isolated 30-second resource window` 退出，返回码 1。超时发生在几何锁写入和提名复算之前。未形成 `ROOT.json` 或主冷结果，新增模拟器初始化、物理步、前向和学习均为零。四项资格为待核。

同一固定协议可在后续心跳遇到合格资源窗口时接续。复核前先确认原作用域退出以及没有新登记，按原门槛和准入预算执行。
