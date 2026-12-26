# T786 八持有续行与普通重置 PPO 小试

| 验收项 | 八持有 PPO | 普通重置 PPO |
|---|---|---|
| eval_north_reset | 安全到达 | 碰撞 |
| eval_north_prefix | 安全到达 | 碰撞 |
| eval_north_noise_1 | 安全到达 | 安全到达 |
| eval_north_noise_2 | 安全到达 | 安全到达 |
| eval_south_reset | 安全到达 | 安全到达 |
| eval_south_prefix | 碰撞 | 安全到达 |
| eval_south_noise_1 | 碰撞 | 碰撞 |
| eval_south_noise_2 | 碰撞 | 碰撞 |
| eval_central_held | 安全到达 | 安全到达 |
| eval_three_posts_held | 安全到达 | 安全到达 |

合计 36 回合、588,060 物理步、16 次实际 Actor 与 64 次实际 Value 更新。配对小试总门 通过。两进程分别重算动作、密度、终局和全部更新。 [执行](EXECUTION.json)
普通臂两批训练和八条验收均沿用原件，另补两条尚未采集的保留根验收。合计含两个工程中断，其中一个耗 1 步，另一个在零步中断。完整回合均只执行一次。
