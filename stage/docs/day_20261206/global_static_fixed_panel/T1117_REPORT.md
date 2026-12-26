# T1117 TRAIN-only 终止分解回报读出

T1117 在既有 T1098/T1099 TRAIN 分区上拟合一次固定岭读出，DEVELOPMENT 只评分。没有使用 T1109–T1111 固定反事实，没有新物理，也没有 Actor 更新。

|模型|DEVELOPMENT RMSE|同起点排序|
|---|---:|---:|
|终止分解读出|4.2404|633/972 = 65.12%|
|固定碰撞项修正|4.2404|633/972 = 65.12%|

该固定分解明显低于 T1099 R2 的 884/972，不能替代现有 Q 代理，也不能接 Actor。`-12 p_collision` 修正没有改善结果，说明仅增加终止概率项不能解决真实回报中进度、朝向、持续时间和接近惩罚的耦合。

本轮仅有一个辅助 Q 参数拟合，不是 Actor 训练。Actor 更新 0，闭环收益未测，训练门保持 NO-GO。

- [协议](T1117_VALUE_DECOMPOSITION_PROTOCOL.md)
- [结果](../../../runs/t817_direction_control/t1117_value_decomp/RESULT.json)
- [独立复算](../../../runs/t817_direction_control/t1117_value_decomp/INDEPENDENT.json)
- [本地读回](../../../runs/t817_direction_control/t1117_value_decomp/LOCAL_READBACK.json)
- [SHA-256](../../../runs/t817_direction_control/t1117_value_decomp/SHA256.txt)
