# T732：完整小网络 TD3 新任务可学习性资格

状态：已完成具体方案、学习内核与元数据静态检查；未 REGISTERED、未 launch，0模型 forward/0梯度/0优化器/0原生。运行适配及真实预检待新时段授权后完成，当前不称可运行实验已经通过预检。

## 要回答的问题

最近冻结主体、只更新20198参数头的结果，不能代替完整策略网络的可学习性检查。本轮只问：一个从零初始化、全部参数参加RL的小策略，能否在固定新任务上形成可复核的确定性能力。它不是抗遗忘方法、不是旧模型晋升、不是解冻B0的单因素因果消融。

选择官方 TD3 更新规则的 Stage 适配，不复制 Cimurs Critic 中断梯度的 `.data` 写法，不称已复现作者论文。原文和逐提交源码审查见 PRIMARY_IMPLEMENTATION_REVIEW.md。没有传统控制器、路径规划器、路点、运行时教师、路由器或TaskID。

## 模型、信号与学习范围

- Actor：120→128 ReLU→128 ReLU→2 tanh，32258可训练参数，从零初始化；固定已有输入均值/尺度仅作单位规范化。没有预训练神经编码器、冻结策略或残差父模型。
- Twin Critic：各为122→128 ReLU→128 ReLU→1，两支共64770可训练参数；target网络只做EMA，不作为冻结特征编码器。
- 使用现有120维完整因果观测包，而非声称直接消费原始720线激光；包含已有传感器派生量和历史字段。无GRU、无隐状态学习，兼容原生载荷的64维carry只能明确登记为零占位，不冒称记忆能力。
- 保留原生drive/steer动作[-1,1]语义及现有真实物理。不得套用Gazebo线速度 `(u+1)/2` 后再做一次Stage映射。
- 行为Gaussian噪声固定sigma=[.2,.2]，最终确定性不加噪；无根据障碍物切换的探索控制器。replay只收实际执行的clip/float32动作。
- 保持现有真实奖励及gamma_native，按每次实际native_counts计算SMDP折扣；所有原任务GOAL、CONTACT、有限任务TIMEOUT终态bootstrap=0。行政超时/丢失终态不得包装成任务终态入buffer。
- 时间字段的确切来源、单位与终态值必须在运行预检核实，未核实不得启动。固定归一化来源、初态、目标、场景、奖励积分和next_state均锁SHA。

## 固定任务、数据及更新量

从T727登记的 training_original_jobs 复用同12个新原起点任务定义，全部 recovery_first=0；只复用初态及元数据证据，不复用旧policy成功动作、hidden或优化器。继承的training_ids还包含旧回放ID，已在零步元数据拒绝后明确只取这12项；原拒绝记录保留。

24个采集块，每块12任务各两次，共576个全新完整回合；固定每块6个exact重生，共144次额外物理重放，均计预算。原始控制策略不同，没有把以前已消费的同policy验收再跑一次。固定单seed20261126732，噪声seed按[seed,block,index]，不扫权重、来源、seed或checkpoint。

每块128次Twin Critic Adam调用，按持续全局偶数计数做64次Actor更新：正式每角色Actor1536、Critic3072。预检另各Actor1、Critic2，总每live/shadow/independent为1537/3074。Twin Critic一次联合Adam调用须同时报告两支梯度，不能冒充两个Actor步；target EMA也不得混成梯度步。旧Actor4096及旧Value计数不增加。

replay上限65536 transition、batch128，actor/critic lr=.001、target smoothing sigma=.2/clip=.5、tau=.005、policy_delay=2。live/shadow使用相同采样批次与噪声状态逐更新一致；独立审计按完整已保存raw及固定FIFO规则重建buffer并重演全部更新。checkpoint须保存online/target/optimizer/RNG/全局计数及buffer重建索引，不能只保存权重。

## 事前固定的验收和解释

只验最终第24块模型，不按验证分数选中间checkpoint；每块模型仍完整保留。601个不同原起点覆盖old403、exposed174、已曝光另24；复用既有exact任务名单共55次重生。原18来源起点已经包含在174中，不再重复评测；固定训练12与保留6分别报告。

现有B0/T721/T727/T729完整来源按SHA直接复用比较，明确网络、初值和算法均不同，不能称同容量同算力单因素胜出。old403仅是能力剖面：从零网络尚未学过旧任务，该分数不能称“忘掉多少”。本轮没有未知地图泛化结论。

新能力进展标记沿用已声明的174中safe≥102、collision≤41，相对B0 safe92；全部逐ID gains/losses、timeout、boundary重叠及训练12/保留6必须披露。标记通过也仅说明一条单seed可学习性结果，不自动准入整合或宣称解决遗忘。未通过则保留完整负结果，不自动新增方法队列。

## 资源和最坏预算

由 build_plan.py 实际逐任务计算，完整数值见PLAN_DRAFT.json：

- max54771724新physics、1754cmd；1376science（576fresh+144exact训练，601fresh+55exact验收）。管理cmd另计，不能把exact当独立任务。
- 六个训练child，每个4块：1200s main+450s audit+60s close；然后old403 3000+360、新174 2700+300、另24 750+180，各留60s收尾。每child完整<2小时。
- 准备900、源码本地快照300、主科学13650、独立audit3540、九child收尾540、最终分析300：最坏19230s，即5小时20分30秒。准备实现未完成，不能把此预算说成已确保收敛。
- own1280MiB；完整raw/24轮start+trained+model及额外128MiB结构上界1202946686B，低于own1342177280B。观测已有runs8601858215B；加own+128MiB余量可进9.5GiB，但**原9.5GiB授权仅限昨夜组，本轮须新授权**。10GiB硬限、free40GiB、原件0删除不变。
- 现有campaignphysics/command/science/audit剩余额度静态准入通过，不提高其上限；本新Actor/Critic预算独立登记。当前准备仅源码/元数据，未提前消耗梯度或物理。
- CPU物理8..15、800%、Nice19、RAM8GiB/noSwap，7worker8..14、部署1thread、CPUonly。Phase只读进程资源metadata；发现物理核/兄弟线程冲突只等待或停止自己注册cgroup，截止不延。

## 运行前仍须通过的工程条件

1. 完整native Actor导出/loader、120观测与时间字段、零carry、动作/密度/tape适配；真实worker取消测试0physics。
2. 小型实际梯度连通、每层参数改变、单步Bellman/延迟更新/目标EMA、完整resume三角色逐位重建；真实预检包含的丢弃更新全部记账。
3. 终态碰撞与timeout同刻、corrupt payload、错scene/goal/prefix拒绝；独立全数组/积分/exact审计。
4. 拓展所有历史root/PID身份/unit/source守卫，包含原T729两FAILED和T731被kill的relay，绝不复活旧任务。
5. 所有科学源码/协议/input manifest完整锁定、本地Git精确tree后唯一launch。前次relay只知道journal记载oom-kill，根因未定位；新运行须使用流式SHA、限制metadata峰值，内置最终分析及独立本地失败收据，不再声称仅启动一个等待进程就保证接力完成。
6. 用户明确新时间及本轮容量后，依据当时剩余时间、完整最坏预算、实际storage和CPU再次准入；不足就明确NOT_ADMITTED。网络/备份保持DEFERRED，不能声称已上传。

建议新窗口（尚未授权）：2026-11-26北京17:00停学习、20:15停native、21:00全停；本轮9.5GiB准入、10GiB硬限不变。旧11月26日07:30/08:15/09:00合同已经全部到期，不能借用旧实验名称延时。
