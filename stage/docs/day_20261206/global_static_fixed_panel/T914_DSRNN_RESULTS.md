# T914 · 作者 DS-RNN 五人单轮车示例

按[锁定的作者代码](https://github.com/Shuijing725/CrowdNav_DSRNN/tree/91fb53c0f81964bbce8dd47960419fa8ab2fa810)使用示例 55554.pt。仅取 test_case 0–3，种子 1000–1003。4/4 到达，0 碰撞、0 超时、0 缺测，共 453 个作者时钟步。单轮车车体半径 0.30 米，逐人相对位置输入，每步 0.1 秒，每次按步前状态判终局，49 秒后优先判超时。事件时间和执行步数相差末次 0.1 秒，保留原顺序。未设置 Stage 越界终止。案例少且为示例配置，不能代表[论文](https://arxiv.org/abs/2011.04820)六组或 500 例。

|案例|到达时刻（秒）|执行步数|离散时刻最近圆盘净距（米）|
|---|---:|---:|---:|
|0|11.0|111|1.987|
|1|10.3|104|0.579|
|2|11.5|116|0.097|
|3|12.1|122|1.653|

直接调用作者 CrowdSimDict、Policy 和原始权重，未用完整 OpenAI Baselines 向量化评估脚本。用单环境、CPU、Gymnasium 空间定义替代旧 Gym 包装，以项目内已编译的 MIT Python-RVO2 默认协作系数 0.5 运行行人，和作者说明所指的上游 RVO2 版本有区别。该实现只用于仿真行人。没有改权重、奖励或判分，没有在本车加入外部控制或规划。

原冷审将 float32 转为 float64 并对等价圆弧式重排，出现 1.04×10⁻⁵ 米偏差。保留[首次失败](../../../runs/t817_direction_control/t914_author/audit/FAILED.json)，按[数字复核协议](T914_NUMERIC_REVIEW.md)仅从记录重建，全部 453 条网络命令相同，机器人位置、航向、速度最大复算误差为 0，逐步行人积分和终局通过。没有补跑。远端未核。

[来源与权重读回](../../../runs/t817_direction_control/t914_ds_source/LOCAL_READBACK.json) · [逐案记录](../../../runs/t817_direction_control/t914_author/collect/RESULT.json) · [独审](../../../runs/t817_direction_control/t914_author/numeric_review/RESULT.json) · [本地 SHA-256](../../../runs/t817_direction_control/t914_author/LOCAL_READBACK.json) · [同底盘协议](T915_DSRNN_PAIRED_PROTOCOL.md)
