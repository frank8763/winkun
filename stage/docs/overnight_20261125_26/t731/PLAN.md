# T731：原续接结束后的一次固定组合对照

资源协调接线更新：用户明确“你们两个合理安排”后，Phase已自行把宽affinity父收束CPU5，双方核验0–7,16–23/8–15,24–31无重叠。T729R因等待资源到原safe recovery18期限真实FAILED，旧relay已STOP，旧源码/合同/STARTED/DONE与本方案原版完整保存在relay_attempt_001。T731科学从未REGISTERED/launch/优化器/native；本次只把等待前序改接资源隔离后的stage-t729-partition.service与finalizer，依旧同一组合候选和50预算，不新增另一候选。新one-shot stage-t731-resource-relay.service用独立STARTED/DONE/contract，不删除或覆盖旧失败收据。原safe-only recovery18也缺完整审计，和exposed174一样在比较中标注missing；完整sigma臂仍是准入必要条件，截止/储存/科学不变。

用户在T729R运行期间明确要求：“这个结束还有时间，再安排一个实验，不要浪费晚上的时间吧”。据此事前锁定一轮safe_terminal_target与sigma退火组合，尚未看到原第二臂最终结果，不按其正负筛选方法或初始模型。此候选与从未launch的旧T730组合设计相同，但旧T730只在两臂完整且均不达标时准入，已经STOP_PREDECESSOR_INCOMPLETE；不改该旧合同或复活旧relay。本任务独立T731、新目录、新独立预算，最多这一轮，不再加方法/seed/权重队列。

## 可以回答的问题

T729R若science/driver/helper/workers/finalizer全部退出，整体工程续接COMPLETE且第二臂sigma_annealing的训练和四验收面板完整auditPASS，就有同B0、同seed、同网络、同144old144new/48ActorValue、同sigma序列的完整对照。T731唯一相对该臂改变的科学变量是学习目标改为无折扣安全终止GOAL=1、其他真实终止=0。因此可以比较此目标在逐步降噪时的增益/损失；相对T727则是两个因素都改变的工程组合。

T729原安全目标臂exposed174未完成，必须始终显示MISSING/provisional，不从原42+7raw或部分成功拼出完整分数。只在四格均有完整验收的面板报告描述性交互combined−safe−sigma+T727；曝光174缺安全目标整格，不能报告完整四因素归因。已曝光同图、单训练seed、条件恢复18不是原起点单policy或未知地图泛化。即使组合更好，仍非已证实全新方法/论文等级。

## 固定科学协议

复用原B0 SHA初始化，冻结原主体/GRU，20198参数残差head，不选T729/T729R最好模型，不续训其权重。12块每块12old+12new，144+144训练轨迹；Actor48、Value48正式Adam各live/shadow/independent，另外各2次丢弃预检，总每角色各50独立新账。旧4096、原T729100和T729R剩余48账不增；不重复已消费学习或验收。原首块B0/sigma.2的24fresh+12exact按SHA/完整payload/owncarry直接复用，0重复物理；新组合目标的学习是独立新梯度。其后11块全新on-policy采样。

无折扣终止安全目标只作用于学习数据视图，原rewards数组不改。Value拟合同一MC目标，保留原优势归一化/PPOclip/Adam/旧均值保持beta1/参考尺度.2/lr/任务顺序/单seed。sigma_r=.2×.1^(r/11)，r=0..11；每块真实采样密度、边界原子、checkpoint采样配置、独立状态重建一致。完整B0前缀仅因果重建owncarry、不入梯度。接收器沿用已预检的guard后重poll方案，原action/absolute期限不延。真实worker/loader、完整payload腐坏拒绝、live-shadow-independent、完整旧末批标签、sigma状态恢复均预检后才唯一注册/launch。

最后一块checkpoint固定完整old403/exposed174/recovery18/另24、619fresh+73exact，逐ID安全到达gained/lost、碰撞、超时、边界重叠和成本与B0/MC/T726/T727/第二臂sigma比较。原practical门old≥383/new≥102/collision≤41预声明，整体未达不得宣称新旧同时改善；T698保留，无自动晋升。

## 时段、容量和离线接力

全沿用已授权11月26日07:30学习停、08:15native停、09:00全停，各action更早absolute从严。本组新physics≤38731761、cmd≤1298、1088新science；prepare900s/snapshot300s/main10050s/audit1890s/close300s/final300s，完整最坏13740s（3小时49分）。按近期实际运行通常约1.5小时，但不是保证。必须在预检优化器和任何native前，按真实T729R完成时刻与实际储存、全账审查整个路径，不能滚动延时。

own832MiB、完整结构上界856753223B、child512MiB；global9.5GiB准入+128MiB余量、10GiB硬限/free40GiB。不会扩大磁盘或删除原件。当前保守保留T729R全960MiB再加本组832MiB会接近或略超9.5GiB余量，所以不能现在宣称科学已准入；只有T729R实际结束后的剩余额度足够，才执行。若不足，记录具体NOT_ADMITTED缺项，不裁掉审计或只保存好样本。

CPU8..15物理核800%Nice19/8GiBRAM/noSwap，7workers8..14，部署1thread、CPUonly。Phase只资源metadata，冲突只暂停自身Stage注册组，deadlines照走。当前科学活跃期间仅准备独立源码/docs和静态metadata测试，0下一模型forward/训练数组/优化器/native，不外写runs或并行archive/source。等待relay仅CPU15/25%/128MiB；实际科学预检在独立8核注册cgroup，源码/输入逐SHA锁定后唯一launch，所有前序unit/helper/finalizer真实退出才开始。

本机one-shot relay无需网络或外部heartbeat，顺序准备→注册→精确本地Git快照→launch→独立finalizer等真退保存完整结果→全停。远端source/主要备份DEFERRED，0请求不收费，所有原始模型/raw/失败0deleted。工程失败保存error和actual账后停止，不重复已消耗native/训练；缺测不得当算法负结果。
