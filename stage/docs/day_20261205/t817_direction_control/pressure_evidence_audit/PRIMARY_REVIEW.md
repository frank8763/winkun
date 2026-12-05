# T817 遗忘压力证据复核

2026-12-05。复核范围包括正式论文正文的方法、公式与结果表，公开作者代码的指定提交，以及 Stage 已存结果。本文为协议研究记录，未运行模拟、训练或作者代码。

## 现有结果的边界

T817 从同一已审 4/4 策略和同一 W′ Adam 状态出发，普通 PPO 和联合保护各使用两批归档数据、冻结优势与冻结 Value 完成八次 Actor Adam 更新。固定旧历史的最大命令差分别为普通臂末步 `0.000854850` 和联合臂全程 `0.000199914`，四个自主闭环起点却均安全到达，两臂都丢 0 项旧成功。命令保护有可测作用，闭环少忘门未过。两个近期起点在更新前已通过，因此本次测到的是保留。四个起点已用于开发，结果适用于这一固定面板。[两批更新](../continual_two_batches/RESULTS.md) · [自主验收](../continual_autonomous_panel/RESULTS.md) · [早先四起点面板](../independent_stress_panel/RESULTS.md)

历史 T801 的 G 在种子 0 丢 1 项旧成功、种子 1 丢 0 项，均匀回放 U 在两种子均丢 0 项。把 T801 种子 0 的两条训练档案和 G 六批更新用于当前共同 4/4 策略及 W′ 优化状态后，两项旧任务均到达，近期与保护对照按预注册截止缺测。历史触发只适用于历史初态，当前资格面板没有观察到旧成功丢失。[历史 T801](../../t801_preupdate_native_retention/RESULTS.md) · [当前 G 压力资格](../g_seed0_pressure/RESULTS.md)

## 一手文献与反证

- **顺序和指标。** Continual World §4.1 用旧任务刚结束学习时的成功率减去全序列结束时的成功率，另报最终成功率，并用新任务学习曲线的面积与单任务参考比较前向迁移。CORA §4.1 式 (4) 在每个后续训练块前后评估同一旧任务，以隔离该块造成的变化，有未见测试环境时用它计算指标。Stage 可对应记录各冻结边界的旧任务成功转失败，以及整段结束后的累计变化。确定性固定面板保留逐例配对和碰撞、超时终态计数，没跑的行政中断单列。[*Continual World*，§4.1](https://proceedings.neurips.cc/paper_files/paper/2021/file/ef8446f35513a8d6aa2308357a268a7e-Paper.pdf#page=4) · [*CORA*，§4.1](https://proceedings.mlr.press/v199/powers22b/powers22b.pdf#page=6)
- **小遗忘值可能伴随学不动。** Continual World 的 CW20 表 1 中，Perfect Memory 的遗忘为 0.07、最终成功率为 0.12、前向迁移为 −1.34。A-GEM 的遗忘为 0.71，接近普通微调的 0.73。PackNet 同表表现较好，其部署使用已知任务身份，与 Stage 单 Actor 输入合同不同。AAAI 2025 一份两页学生论文在五个连续任务、每任务一百万步、20 个种子的比较中，PPO 普通微调的遗忘小于 SAC（0.271 对 0.764），最终成功率也更低（0.164 对 0.212）。PPO L2 的遗忘为 −0.016，而前向迁移为 −0.138。两项研究支持同时看保旧与新技能习得。各数字的大小及方法排序只适用于各自基准。[*Continual World*，表 1](https://proceedings.neurips.cc/paper_files/paper/2021/file/ef8446f35513a8d6aa2308357a268a7e-Paper.pdf#page=8) · [§6.1 的任务身份限制](https://proceedings.neurips.cc/paper_files/paper/2021/file/ef8446f35513a8d6aa2308357a268a7e-Paper.pdf#page=9) · [Dziarmaga 等，表 1](https://ojs.aaai.org/index.php/AAAI/article/download/35251/37406#page=2)
- **归档数据与实时 PPO 回合回答不同问题。** PPO Algorithm 1 允许同一批数据内多次更新，每轮仍由该轮的行为策略采集环境交互并计算优势。T817 的共享归档数据适合隔离同一更新输入下的保护效果。真实顺序 PPO 应在策略分叉后由各臂自己的当前策略收集后续新批次，并记录行为策略、对数概率、优势与更新预算。相同任务顺序、复位起点和配对种子用于比较，闭环轨迹可以随策略分叉。这时估计的是包含交互分布变化的整体效果。Continual World 使用 Sawyer 机械臂、夹爪与物体坐标、四维动作、塑形奖励及物体到目标的距离判据。两项基准研究均未给出适用于 Stage 车体、局部观测、控制频率和安全到达判据的最小训练剂量。[*PPO*，Algorithm 1](https://arxiv.org/pdf/1707.06347#page=5) · [Dziarmaga 等，实验方法](https://ojs.aaai.org/index.php/AAAI/article/download/35251/37406#page=2) · [*Continual World*，§4.2](https://proceedings.neurips.cc/paper_files/paper/2021/file/ef8446f35513a8d6aa2308357a268a7e-Paper.pdf#page=5)

## 作者代码的静态核对

核对 AAAI 论文链接的仓库提交 `923f06dfc08ef196b18613ac1a9202f7059529cd`。入口为一个顺序训练环境建立每个任务的测试环境与总步数。环境按固定步数切换任务，边界时结束回合并标记截断。PPO 循环从现时 Actor 取动作、记载该动作的对数概率，定期取缓冲数据更新。训练和测试环境分别建立，但共享任务定义，训练环境还拼接任务身份向量，入口则有 `hide_task_id` 配置。因此可引用它的环境切换与评估结构，未核实论文每次运行是否隐藏任务身份。该提交入口从 `utils/run_utils.py` 导入 `get_ppo_class`，该模块正文只定义 `get_sac_class`。主分支的当前源文件支持上述静态检查，论文原运行版本和复现能力仍待验证。未导入或复制代码。[训练入口](https://github.com/arczi21/continualworld-ppo/blob/923f06dfc08ef196b18613ac1a9202f7059529cd/run_cl_ppo.py#L52-L107) · [任务边界](https://github.com/arczi21/continualworld-ppo/blob/923f06dfc08ef196b18613ac1a9202f7059529cd/continualworld/envs.py#L131-L177) · [PPO 循环](https://github.com/arczi21/continualworld-ppo/blob/923f06dfc08ef196b18613ac1a9202f7059529cd/continualworld/ppo/ppo.py#L530-L596) · [入口导入](https://github.com/arczi21/continualworld-ppo/blob/923f06dfc08ef196b18613ac1a9202f7059529cd/run_cl_ppo.py#L1-L12) · [类选择模块](https://github.com/arczi21/continualworld-ppo/blob/923f06dfc08ef196b18613ac1a9202f7059529cd/continualworld/utils/run_utils.py#L1-L30)

## 对下一份有界协议的推论

1. **先资格核验，再独立验证。** 用允许使用的开发任务族在当前共同初态上判断普通 PPO 是否因一个事先限定的后续训练块而丢失旧成功。预先锁定可试序列、剂量和截止，记录每个候选，包括普通臂全保留的结果。通过后固定方法、训练序列规则、评价起点生成规则、指标和比较时点。正式验证用预先锁定、未参与训练、修正和压力选取的旧任务实例，以及新的训练种子。若只有原父策略和固定开发面板，结论为该父策略与面板下的条件性效果。正式验证中普通臂全保留的配对也计入，不能只统计普通臂丢过的配对。[*CORA*，§4.1](https://proceedings.mlr.press/v199/powers22b/powers22b.pdf#page=6) · [Cawley 与 Talbot，§5](https://jmlr.org/papers/volume11/cawley10a/cawley10a.pdf) · [Dwork 等](https://pubmed.ncbi.nlm.nih.gov/26250683/)
2. **匹配对照并测新技能。** 每组从相同 Actor、Value 和两者优化状态开始，匹配任务顺序、环境预算、训练时长、更新规则、参数范围和奖励判据。普通 PPO 给出遗忘压力，旧命令保护单独一臂衡量保护本身，联合保护臂衡量额外修正是否有益。已有冻结父策略数据可作零更新参照。保留实际非零更新及更新幅度诊断，另预声明后续任务在父策略上的成绩、固定交互预算下的终点成绩和允许的成绩差。资源许可时用新任务学习曲线或单任务参考测样本效率。对照旧丢失为零时记录本次无法显示少忘差异。联合臂保旧若伴随低于预定门槛的新任务表现，应呈现这一取舍。[*Continual World*，§4.1 与表 1](https://proceedings.neurips.cc/paper_files/paper/2021/file/ef8446f35513a8d6aa2308357a268a7e-Paper.pdf#page=4)
3. **以独立学习序列为复验单位。** 对每个固定剂量，用同一组复位起点配对测更新前后，只在父策略成功的旧实例中定义成功转失败，同时公布父策略覆盖度、各臂末次成功率及成功恢复。主比较是普通臂的旧成功丢失数减联合臂的丢失数，旧命令保护臂提供第二个同口径比较。跨训练复验以独立执行的学习序列为单位，记录训练种子、任务顺序和父策略。冷进程逐字节复算验证了运算一致性，物理步数、同一轨迹的重生和同组内多个时间点都不能扩大训练样本量。当前两个固定旧起点只报告配对计数，不据此报总体置信区间或等效。[*Deep RL at the Edge of the Statistical Precipice*，§2 与 §4.1](https://proceedings.neurips.cc/paper_files/paper/2021/file/f514cec81cb148559cf475e7426eed5e-Paper.pdf#page=5)
