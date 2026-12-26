# 条件高度姿态域的逐步记账与截停接口

此块只核执行接口，不读取已关闭候选的原生状态。主审各从原许可训练参考初始化一次，核已证高度域的实际自由基座和七轴关节地址。为原 Session 的同一个决策持有循环注入固定合成返回，模拟底盘姿态域违反、矩形场界违反及同一步的原生终止信号。禁所有真实 MuJoCo 步进和策略前向。合成位置只进入计账回调，实际参考模拟状态不变。 [条件高度](../arm_drive_height_domain/FINDINGS.md) · [旧场界截取](../west_extension_reset_contract/FINDINGS.md)

固定三个序列，分别是第三步第二轴越域和越界并同报到达、第二步低底盘且同报碰撞、首步越界并同报原生超时。额外读取 2° 倾角姿态，验证超过 1° 的域判断及缺测。监控须先完整计入越域或越界的那一步，再保存同一步的原生旗标和越界侧，随后在生成普通决策行前停止。截停不计为安全到达或普通训练样本。主算按数组及四元数竖向分量，冷审按逐项比较与夹角公式复核。三个合成调用只给出代码路径证据，新候选的姿态域仍需要本身零步和逐物理步覆盖。 [旧根收尾](../west_extension_southbound/FINDINGS.md)

2026-12-07 核对 MuJoCo 积分接口与 Gymnasium 原生终止和外部截断的区分。监控只用于实验结果核验和有界退出，不改变策略输入、动作或原始终止位。 [积分接口](https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html#mj-step) · [终止与截断](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/)

CPU14／15 单核单线程 CPU-only，含 SMT 连续隔离 30 秒。合计 8 GiB 零 Swap，准入 120 秒，主冷各 85 秒，科学墙钟 240 秒，备份 150 秒，新增 2 MiB、单件 192 KiB。每角色一次原参考零步，零完整原生、真实物理、模型前向、采样、更新及验收。
