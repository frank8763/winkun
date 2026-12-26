# T961 · Liu 等 20 人预测导航原接口小样本

2026-12-15。使用[论文](https://arxiv.org/abs/2203.01821)对应的[公开随机行人策略](https://github.com/Shuijing725/CrowdNav_Prediction_AttnGraph/tree/390773137be04ed14e27620dc5fd7c5e1a5b1f62/trained_models/GST_predictor_rand)和随附 GST 预测器，按 16 个不同首态检查预测、策略和仿真联动。**到达 13/16（81.25%），碰撞 3，超时 0，工程缺测 0，共 782 个作者环境步。** 原环境没有 Stage 的越界终止。成功任务在动作前判定到达的时间中位数为 12.5 秒。

![16 个原接口案例](../../../runs/t817_direction_control/t960_961_display/GST.png)

|碰撞案例|环境种子|判定时刻|执行步数|
|---|---:|---:|---:|
|00|1425|8.00 s|33|
|02|1427|10.00 s|41|
|15|1440|1.75 s|8|

每步 0.25 秒，按作者次序先判定再执行动作，所以最终时间比判定时刻多 0.25 秒。可见人位置来自作者环境，有稳定人员编号。GST 从五帧历史预测后五帧，预测信息进入循环策略。782 个决策中有 766 个的未来位置输入与简单复制当前坐标不同。该核对可排除全程未接预测的错误，无法量化预测对到达率的贡献。没有运行去预测对照。

原始 500 个案例的计数容量不变。用指定案例 0–15 的方式防止向量环境自动重置再加评估函数重置，逐一核对实际种子 1425–1440、16 个不同的首态、首次动作和预测输入。CPU 实现使用作者模拟器、网络及推理函数，与默认整批脚本有设备、重置、随机流和兼容层差异。作者报告和随库日志见[来源核查](COMPARISON_CROWD_SOURCES_20261215.md)。此处没有在这批 20 人任务上运行 Stage，也没有将全向速度强行等同于受限车辆控制，不能用这一结果与本车五人 3/4 或动态全场 23/24 排名。

## 复核与运行记录

- 首次准备读旧 RVO2 构建进程记录时使用了错误键名。原记录为 startticks，较新的记录为 ticks。首次准备在登记之前退出，0 尝试、0 环境步。保留[错误日志和源快照收据](../../../runs/t817_direction_control/t961_prepare_error/LOCAL_READBACK.json)，按来源读取对应键并验证原进程已退出，之后唯一登记。没有重复运行正式案例。
- 正反顺序各 16 项零步通过，16 工人只用 8–15 与 24–31。166 次采样无重叠，20 个登记进程均已退。独立冷进程对照原始观测逐拍复算 GST 与动作、限速后的本车运动、圆盘接触及判定次序，无额外环境步。未重新推演 ORCA 人群动力学。0 Stage 物理步、0 训练更新。151 件本地逐项 SHA-256 读回通过，远端备份未核。

[协议](T961_GST_PROTOCOL.md) · [登记](T961_GST_AUTHORIZATION.json) · [54 个作者文件](../../../runs/t817_direction_control/t961_gst_source/TREE.json) · [原始逐例结果](../../../runs/t817_direction_control/t961_original/measure/RESULT.json) · [独审](../../../runs/t817_direction_control/t961_original/audit/RESULT.json) · [本地读回](../../../runs/t817_direction_control/t961_original/LOCAL_READBACK.json) · [隔离记录](../../../runs/t817_direction_control/t961_original/measure/SAMPLING.json)
