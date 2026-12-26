# T1285A　原实验的五个未启动阶段接续

[原协议](T1285_COMMON_CLOCK.md) · [原登记](../../../runs/t817_direction_control/t1285_common_clock/REGISTRATION.json) · [合成](../../../runs/t817_direction_control/t1285_common_clock/FIXTURE.json) · [独审预报](../../../runs/t817_direction_control/t1285_common_clock/FORECAST.json) · [让行原件](../../../runs/t817_direction_control/t1285_common_clock/FAILURE_1798257706592809291.json)

T1285 主预测派发前资源检查检测到物理核重叠。没有 MAIN_FORECAST_START，未执行主预测，未解码评分标签。保留原九件 61137458 字节，核 2340 个既往 PID 与 startticks。仅只读引用原独审预报和数组，不再执行合成或独审预测。唯一接续序列为主预测、双封、独审评分、主评分、验收。沿用原预测代码，评分脚本只改独审预测读入路径，逐字验证。所有假设、方法、键、门槛和预算不变，累计占用原上限 480 MiB，接续目录至多 420 MiB。剩余阶段各限一次，每阶段 ≤150 秒，工池 ≤125 秒。重叠时 Stage 让行，未获准前不得派发。逐件 SHA-256 读回，禁止训练和闭环。
