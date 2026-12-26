# T786 配对 PPO 第二训练随机流复验

| 验收项 | 八持有 PPO | 普通重置 PPO |
|---|---|---|
| eval_north_reset | 碰撞 | 安全到达 |
| eval_north_prefix | 安全到达 | 安全到达 |
| eval_north_noise_1 | 安全到达 | 安全到达 |
| eval_north_noise_2 | 碰撞 | 碰撞 |
| eval_south_reset | 碰撞 | 安全到达 |
| eval_south_prefix | 碰撞 | 碰撞 |
| eval_south_noise_1 | 碰撞 | 碰撞 |
| eval_south_noise_2 | 碰撞 | 碰撞 |
| eval_central_held | 安全到达 | 安全到达 |
| eval_three_posts_held | 安全到达 | 安全到达 |

合计 36 回合、590,272 物理步、16 次实际 Actor 与 64 次实际 Value 更新。配对小试总门 未通过。两进程分别重算动作、密度、终局和全部更新。 [执行](EXECUTION.json)

本块从原冻结 T786 独立初始化，只改变训练随机流及 Value 初始化种子。主门要求再次获得北墙确定性八持有独有收益并通过原配对保持门。与前一训练实例共享已见根和验收随机流；不是新场景泛化或独立验收样本。冻结 T501/T786 八持有仍为 0/2；新正式资格计数为零；安全强化学习为零，心跳停止。
