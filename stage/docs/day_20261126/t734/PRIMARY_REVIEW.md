# T734：Actor 延后准入的一手证据与单候选审查

2026-11-26。采用 research 技能的独立新上下文审查；只读 Stage 文本/JSON/源码及下列一手论文、作者源码。本审查未加载模型，未执行 forward、梯度、optimizer、native 或实验入口；只新增本文，不注册、启动或追加科学队列。未读取 Phase 聊天、研究、模型或结果，也不声称读过全部 Stage 聊天历史。

**建议只推进一次“首1024次Critic调用不准入Actor”的有界候选，作为早期策略更新时序的机制试验；不把它称为已经找到修复。** 1024没有文献支持的Critic合格阈值，也没有数据支持其成功概率高于示范方案。本次选择的依据是：T732/T733已经直接定位到首个更新块的具体恶化，改变准入时序能保留从零、同容量、同奖励的数据条件并产生可解释的新证据。示范支持方案同时改变学习信息来源，当前不混入、不排队。

## 项目证据及其边界

依据：[当前状态](../../RESEARCH_STATUS.md)、[T732协议](../t732/PLAN.md)、[T732复盘](../t732_postmortem/FINDINGS.md)、[T733原结果](../t733/PAIRED_RESULTS.json)、[先前一手审查](../t733/PRIMARY_REVIEW.md)、[现有TD3内核](../../../experiments/t732_full_network_td3/td3_core.py)与[replay内核](../../../experiments/t732_full_network_td3/learner.py)。

T732完整576条fresh训练轨迹、158844个decision均无安全GOAL；正式3072次联合Twin-Critic Adam、1536次Actor Adam。首24条轨迹的384个事前固定状态上，Actor两维的`|u|>=.95`比例由0变为首64次Actor后100%；首批输入未触发归一化±10裁剪。T733同12个原训练起点上initial/first64/final1536均0/12安全到达；initial与first64各12次timeout且无collision，终点距目标均值4.734→8.117m，12项全部变远；最近距离仍有4项改善、8项恶化。证据支持“此次早期更新改变策略并恶化部分明确闭环指标”，不支持“安全成功率已经下降”“唯一根因就是Critic”或“完整网络RL不可学”。[上述项目原结果](../t733/PAIRED_RESULTS.json)

现有内核的Critic target更新位于Actor延迟分支内。若简单把整个分支放在`critic_steps>1024`之后，会同时改变Critic-target时钟，无法声称仅改Actor准入。本候选必须把Critic-target EMA与Actor是否准入分开；这是保留原全局时钟的必要实现，不是额外搜索项。[本地内核](../../../experiments/t732_full_network_td3/td3_core.py)

## 一手依据、反证及移植限制

| 一手来源与实际查看范围 | 能支持的内容 | 不能支持的内容 |
|---|---|---|
| Fujimoto等，ICML2018，[TD3原文](https://proceedings.mlr.press/v80/fujimoto18a/fujimoto18a.pdf)，§5.2、§5.3、Algorithm1、§6.2 | 降低策略相对价值更新频率有机制和实验证据；target smoothing估计的是加噪目标策略的价值 | 没有Stage的1024步准入阈值、收敛证书或导航成功保证；delay2不是“先Critic预热8轮”的原算法 |
| 作者固定提交`34770ccdcb51df6f6c7d85c1ba7e40d71b940d16`，[main.py](https://github.com/sfujim/TD3/blob/34770ccdcb51df6f6c7d85c1ba7e40d71b940d16/main.py)、[TD3.py](https://github.com/sfujim/TD3/blob/34770ccdcb51df6f6c7d85c1ba7e40d71b940d16/TD3.py)，训练循环/更新函数 | 作者默认先25000步均匀随机采样，随后每decision训练；原更新函数每2次Critic更新Actor及两类target | 作者这25000步没有Critic-only学习，不能冒称与本候选等价；Stage完整回合分块更新、sigma=.2、lr=.001、128宽网络、SMDP/有限任务终态均非该作者配置精确复现 |
| 同题一手研究稿[Finetuning from Offline RL: Challenges, Trade-offs and Practical Solutions](https://openreview.net/pdf/3e353c136b333f19e75cf99a78f1ff6b408c3532.pdf)，附录C.5/C.6 | C.5中增加delay可缓和早期collapse；C.6记载先500K在线步仅做policy evaluation，恢复策略优化后仍collapse | 离线预训练后微调与Stage从零不同，不能直接否定本候选；但明确反驳“多训Critic就足以保证Actor安全”的普遍说法 |
| Nair等，[Overcoming Exploration with Demonstrations](https://arxiv.org/html/1709.10089)，§IV、VIII；Vecerik等，[DDPGfD](https://arxiv.org/pdf/1707.08817)，方法/实验 | 已有示范buffer、BC辅助、Q-filter或优先回放等成熟途径，成功经验可以提供纯探索缺失的信息 | 不能把加入旧教师成功称为原创算法、纯从零在线RL或已证实适用于当前12起点；Nair消融也显示仅把示范放入buffer不足以解决部分长程任务 |

检索日期为2026-11-26；未穷尽全网。TD3作者源码本次重新读取了上述固定提交；未复制作者代码到新文件，许可证以既有实现审查及准备阶段核验为准。反证具体采用上述OpenReview匿名审稿版本；其C.6内容不能归称为只含14页的[arXiv v1](https://arxiv.org/pdf/2303.17396)原文。这里只用该特定版本的实验反例，不提升其发表状态。

## 唯一建议设计：固定准入时钟，不追加方法

同T732初始完整checkpoint/归一化SHA、seed20261126732、12原起点×每轮2次×24轮、原生动作/奖励/终止、sigma=.2、lr=.001、replay65536、batch128、每轮128次Critic以及所有网络容量；没有旧任务保持项、教师、均匀探索、课程或学习率网格。训练首24条initial+noise数据及对应已完成exact按输入SHA、任务/噪声/策略/完整数组与审计证据直接复用，进入真实live replay；不得再做同一批物理，也不得把它们算成24条新独立采样。[T732原合同](../t732/PLAN.md)

以下为本审查对所提设计的精确定义；须在新协议中锁定并实测，不是已通过实现收据：

1. 持久全局Critic计数1…1024，仅Critic Adam；每个偶数仍执行`tau=.005`的Critic-target EMA，共512次。Actor online/target逐位保持initial，Actor Adam状态不产生更新。学习率、采样批次/target-noise的RNG消费规则不变，不通过跳过Actor分支意外跳过任何Critic噪声。
2. 第1024次仍无Actor；第1026次Critic之后才是首个Actor更新。之后沿用原全局偶数delay2；Actor-target仅在实际Actor更新后按原EMA更新。第9轮末Critic1152/Actor64，第24轮末Critic3072/Actor1024；不补回少掉的512次Actor，不延轮数。
3. 前8轮采集策略均为initial+原sigma噪声；这192条逻辑训练轨迹只含首24条历史复用，其余须按新协议采集。第9轮采集时Actor也尚为initial，完成该轮采集后才开始Actor学习。由准入改变造成后续访问状态/replay改变，是这个在线干预的结果，不能宣称24轮训练数据仍与T732全部相同。
4. T732作已完成历史配对控制，完整raw/audit/SHA复用，不重训它。首Critic更新前的完整online/target/optimizer/RNG应与T732初始状态一致；因两臂早期Actor不同，后续target、轨迹与batch内容会分岔。可保持采样随机流规则和更新次数，不能承诺后续Critic数值逐位等同T732。

**1024的合理性仅是事前固定、8个完整块、总Critic预算的1/3，并在余下16块留下1024次Actor机会。** 它是有意留出较长固定策略评价阶段的工程点，不是由TD loss、MC差值或论文推导的最小充分长度。按现在证据，没有理由把1024叫“optimal”，也不应试完再改512/2048。本设计同时减少Actor总更新量并改变早期行为覆盖；实验能识别这个准入制度的总效应，不能单独区分“Critic更准”“Actor少走了512步”及其数据反馈。

## 必须回答的结果，而非只看不饱和

按本轮明确限定的[方案](PLAN.md)，最终模型固定为round23，完整验收exposed174、prospective24，另拆报其中原12/dev6，按任务ID避免重复物理；不依中间得分选模或自动扩训。old403明确为NOT_SCHEDULED：在约972MiB完整结构上界和从零可学习性问题下，减少这一能力剖面具有合理范围依据，但必须披露验收范围较T732缩小，不能声称本轮完成新旧全域比较、旧能力保持或遗忘评估。保留174原进展标记、安全GOAL/CONTACT/TIMEOUT和逐ID得失；与T732/B0只比较共有面板。同地图已曝光起点不叫新地图泛化。这是方案范围审查，非storage实测或实验完成证明。

机制读数可以从正式保存的checkpoint在事后零native分析中产生：同一固定384状态上initial、Critic1024/Actor0、Critic1152/Actor64、最终3072/1024的两维饱和率/动作位移，并与T732的Actor64和Actor1024固定checkpoint读数并列。Actor0时不饱和是冻结的必然结果，**Actor64以后是否仍立即饱和才有鉴别力**；最终完整安全到达才是能力依据。

本轮方案另固定round8（Critic1152/Actor64）原12训练起点的12fresh+12exact，与T733已审initial/first64历史控制逐ID比较闭环距离、终态和动作饱和。这一有限新增native探针可直接检验相同Actor更新次数下的退化是否改变，比只看冻结状态输出更有信息；它需独立计入命令、physics、raw、审计和墙钟，exact只验证再现而不增加独立样本数。探针无论结果如何均不改变预热长度、24轮训练或最终round23选取，不追加optimizer或调参；它也不能分离Critic先行、额外初始策略数据和更新时点的各自效应。此处认可明确有界的方案调整，不声称探针已执行或其预检已PASS。[本轮方案](PLAN.md)

以下均为研究判断，而非已经获得的结果：若启用后仍迅速饱和且无safeGOAL，则该固定预热制度不足，不能继续靠更长warmup或lr网格挽救解释。若减少饱和但仍0成功，只说明输出退化形态改变，不能报告导航进步。若出现安全GOAL，仍需完整面板、exact及独立重建通过；单seed只是一例可学习性进展，不能证明Critic动作排序正确或算法普遍优越。

小TD loss不提供策略动作附近的排序证书；含噪行为MC也不是确定性Actor或target-smoothed策略Q的真值。本设计预热时Actor-target固定，只是使bootstrap目标的策略部分较稳定；Critic-target仍在变化，replay仍扩展，神经逼近仍可能在数据外动作上失准。启用Actor后分布还会再次改变。因此不得把Critic预热完成写为“Q已合格”。[TD3 §5.2–5.3](https://proceedings.mlr.press/v80/fujimoto18a/fujimoto18a.pdf)、[本地行为与target-noise定义](../../../experiments/t732_full_network_td3/td3_core.py)

## 为什么本次不替换为示范支持，以及准入状态

成功示范在“576条探索都无safeGOAL”时有直观吸引力，但现有证据尚未核实一个固定旧成功源对当前12起点的覆盖、动作/120维观测/奖励/终态和时标合同；仅有历史教师成功不等于当前任务具有可用示范。示范buffer、采样比例、是否BC/预训练及Q-filter都会增加设计选择，且不再回答“纯从零TD3的早期准入是否足以改变这次退化”。因此本次保留唯一准入候选；不声称示范更差，也不把它预授权成失败后的下一轮。[示范方法一手来源](https://arxiv.org/html/1709.10089)

科学上可进入具体准备；**工程上本文没有给出READY/REGISTERED/launch结论**。新候选必须独立记全角色正式Critic3072/Actor1024及实际预检、shadow、independent费用；原T732计数已全部消费，不能借其未用额度或改写原账。首24条复用节省physics，并不减掉本轮在其上实际执行的Critic更新。新全量storage/physics/命令/准备与审计最坏时长须按复用后的实际方案重新核算，不从旧最大预算直接口算为已足够。

须有边界实测：Critic1024→1025→1026、Critic-target偶数EMA、Actor-target精确冻结、预热checkpoint恢复/RNG/buffer及live-shadow-independent逐位一致；全部锁SHA后才能唯一launch。今日北京时间17:00停止学习、20:15停止native、21:00全停以及更早action期限不延；能否在当前时刻装下完整最坏训练和最终验收，由主流程重新准入。容量授权也以本轮适用的记录及实际占用为准。本审查未作资源占用/时限实测，不把旧窗口、旧9.5GiB记录或已耗计数自动转给新ID。保留T698与全部T732/T733负结果、模型、raw、失败和归档SHA；没有额外方法队列。
