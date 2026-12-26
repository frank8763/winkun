# T1272A　同一交叉比较的输入装配故障接续

[原协议](T1272_STATE_READOUT.md) · [原登记](../../../runs/t817_direction_control/t1272_state_readout/REGISTRATION.json) · [异常](../../../runs/t817_direction_control/t1272_state_readout/FORECAST_EXCEPTION.json) · [失败](../../../runs/t817_direction_control/t1272_state_readout/FAILURE_1798249291113198143.json) · [已完成边界](../../../runs/t817_direction_control/t1272_state_readout/FIXTURE.json)

原目录 8 件 1068507 字节只读。原登记和三项合成完成。独审入口在装配首批输入时把 I 轨迹字典 i 覆盖成批次整数。所有任务都须先取 i['records'] 才能进入 cpu，首批全部输入均不可能越过此处，没有产生任何臂预报。主算、封存和读标未开始。原故障保留，不重派原入口和三项合成。

只允许将 I 轨迹字典变量 i 改名为 inertia，核对与原源码逐字替换一致；原评分脚本不变。接续独审尚未到达的几何计算、主预报、封存、独立评分、主评分、比较六阶段各一次，各 ≤150 秒。原科学预算不增加，原件加接续总计 ≤192 MiB，接续限 190 MiB。原假设、两个缺格、分区、边界、硬门、资源、封存顺序和失败保留要求一律不变。仅限原 T1272 单项，不进行任何训练或外验。