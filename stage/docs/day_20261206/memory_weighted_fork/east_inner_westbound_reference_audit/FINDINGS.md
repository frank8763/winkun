# 东部内带西向墙门后箱柱静态结果

| 静态门 | 结论 |
| --- | --- |
| route | 通过 |
| endpoint_separation | 通过 |
| training_identity | 通过 |
| evaluation_identity | 通过 |
| field | 通过 |
| body | 通过 |
| reference | 通过 |
| target | 通过 |
| obstacle_separation | 通过 |
| early_opposed_wall_tips | 通过 |
| early_downstream_post | 通过 |
| later_opposed_box | 通过 |

场界 4.147187000 米；参考弧 1.199998000 米；目标 1.199998000 米。全车名义／末段下界 0.227187331／0.047187331 米。

78 条路线／17,274 个覆盖盒；9 条越界只排除。主冷各 CPU14／15、单线程、含 SMT 连续隔离30秒。新增初始化、原生、物理、模型前向和学习均零。异终局 1/2、同前缀0，心跳停止。 [协议](PROTOCOL.md) · [执行](EXECUTION.json)

本块仅更正西向参考段上下界次序：原2.384861米不使用，更正后为1.199998米，仍通过0.30米门。主冷逐物体结果一致；原静态源、结果和错误登记完整保留。12项静态门全过，接续依本更正结果和两份备份。
