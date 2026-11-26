# T734：固定Critic先行的单一机制试验

用户2026-11-26“继续推进，认真思考”后登记一条独立候选；仍受今日17:00学习、20:15native、21:00全停和更早action截止，不延T732/T733。没有保证收敛或新颖性。不是换权重/学习率/seed队列。

唯一训练变化：原T732同initial SHA、seed20261126732、全部24轮/每轮24原始新起点、奖励、归一化、32258全Actor/64770TwinCritic、replay65536/batch128/lr.001/sigma.2/128Critic每轮。前1024个Critic时钟禁Actor，第1026个Critic时钟首次Actor，之后原delay2。Critic-target EMA保持每偶数Critic；Actor-target在实际Actor更新后EMA。1024只是事前固定首8/24轮，非论文或验证支持的“Critic合格”门槛，不看结果调整。全程仍从零无GRU、无预训练body、无旧保持损失/teacher/规划器/路点/TaskID。

三角色各正式Actor1024/Critic3072，加预检Actor1/Critic3=1025/3075独立新账，旧Actor4096和T732已消费账不增。预检在合成计数器1023处测试1024禁Actor+Critic-target EMA、1025禁Actor、1026开放Actor；实际只3个Critic+1Actor，不能把注入时钟算1023次已执行更新。全24轮start/trained/model、Adam/targets/RNG/FIFO按raw重建，live-shadow与独立全预算一致。

原同初始策略首24fresh+6exact完整raw/seed/modelSHA与audit按原件直接复用，0重复物理；后23轮552fresh+138exact。所有共同初态/任务/目标/horizon原样。首8轮Actor SHA必须等初始SHA。无预热均匀随机探索、无新课程或成功示范混入，故未解决成功覆盖缺口；这是有反证风险的一次机制试验。

固定首开放64Actor模型（round8，累计Critic1152）在原12训练起点12fresh+12exact验收，与T733已审initial及首64模型逐ID距离/成功/动作饱和比较；不据此挑checkpoint或变更后续训练。最终round23完整174+另24，共198fresh+35exact，train12/validation6拆分。403旧起点本轮NOT_SCHEDULED：从零尚未学过旧任务，无遗忘结论；不能把本轮当完整新旧比较。最终能力标记仍174safe>=102且collision<=41，对B0及T732同面板诚实比较，0成功或只动作不饱和均不叫能力突破。保留T698，无自动下一候选。

六训练child各1200main+450audit+60close；第三child后首64探针600+180+60；最终174为2700+300+60、另24为750+180+60。准备900/local snapshot300/final300；最坏16650s=4小时37分30秒，学习部分须在17:00前完整准入；单child均<2h。自身1000MiB，完整结构上界约972MiB；global9.5GiB准入+128MiB margin/10GiB hard/free40GiB不变，原件0删除。campaignphysics/cmd/science/audit剩余独立核算，不借用已消费学习预算。

CPU8..15物理800%Nice19/RAM8GiB/noSwap，7workers8..14、CPU部署1thread、无GPU；Phase只读资源metadata，冲突只暂停本Stage组，绝对截止照走。全部前序root/unit/source/helper/driver/finalizer/postmortem实际退出，扩T733全部原件及历史guard强守卫；协议/源码/inputSHA锁定、本地精确Git tree、真实0physics worker/helper/corruptpayload以及明确更新预算预检全部PASS后唯一launch。全程本机driver/finalizer离线顺序，不依赖外部heartbeat；remote/source/backup DEFERRED，0requests0charge。任一工程失败先真退保留error/raw/actual，禁止重复已消费更新或物理。
