# 南内带训练起态 PPO 配对小试

| 验收 | 3,600 步训练起态 | 800 步训练起态 |
|---|---|---|
| eval_north_reset | collision | arrival |
| eval_north_prefix | arrival | collision |
| eval_south_reset | arrival | collision |
| eval_south_prefix | collision | arrival |
| eval_central_held | arrival | arrival |
| eval_three_posts_held | arrival | arrival |

合计 424,036 步，16 次 Actor 和 64 次 Value 更新。
配对门未通过。
