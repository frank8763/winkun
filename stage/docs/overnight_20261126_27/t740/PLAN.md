# T740：闭环恢复合格数据是否比继续名义BC更有效

状态：**PREPARATION_ONLY，未REGISTERED，未launch，未做新gradient/optimizer/native**。用户已要求检查并准备今天通宵实验，尚未授权11月27日夜间时段/本组独立计算账和新增磁盘准入。以下是一次事前锁定的两臂数据机制对照，不是滚动方法队列。

## 由完整结果改变的问题

T739全训练与行为audit PASS，实际science/driver/helper/workers/finalizer/unit全部退出，15138inputstat0变化，finalizer完整SHA0失配。当前BC同12训练起点8safe/0collision，T738 reset7safe/2collision，T739接受前目标改善+逐IDlatentKL门3safe/1collision；T739新增0、丢BC5。四次提案中3次接受，最终经验目标从4.571e-6降至-.004639、逐ID对BC KL均<=.01，但闭环退化。它排除了“只需让这批代理目标下降并缩小KL就能保住能力”的充分性解释，不证明所有PG或KL控制无效。

本组停止继续PPO/KL/lr/权重扫参。问题改为：**在同一已经8/12的固定容量BC策略边界，补充在其实际偏离历史上经过真实恢复验证的教师后缀，能否比同样更新次数的名义轨迹继续拟合更有效？** 先获得共同的新能力参考，尚不声称解决旧403遗忘。DAgger/DART/LocoDAGGER提供相关原则，不是本组完整复现或原创算法；一手依据、作者实现/限制与反证见PRIMARY_REVIEW。

## 不变资产和一次对照

两臂均从T735保存BC Actor开始：SHA `dd927d613b2f8cd5ab92668affc2e41536668afbda89227506f8bd91a73a8db5`，policy `59ad00aa5e84ca4a89b671bb4ceb97e5c2d998f7ca39aa2bdce55ad4b3181947`。全部部署tensor 2,783,560B，87,780可塑参数（含GRU37,248），mean/scale/centers/radii固定。两臂均reset Actor Adam，lr3e-4、clip_grad_norm .5、float64/torch1thread、完整序列BPTT。无Value、无PPO、无随机RL采样、无新网络模块/扩大容量。部署仍单神经Actor、确定性clip-float32均值；sigma元数据.2保持不改，无运行时teacher/router/TaskID/规划器/路点。

原12训练ID、6开发ID、nominal成功来源compact9/replay50三项，均沿T735事前assignment。既有BC256更新不重训、不恢复过期T735独立audit；该audit始终MISSING。新128步及其shadow/independent只认证本组从保存边界开始的计算。

- A `nominal_control`：每ID两份相同原nominal成功trajectory，共24slot。
- B `qualified_augmentation`：每ID第一slot仍是原nominal；第二slot在该ID新恢复safe+exact+audit PASS时换成其纠正后缀，否则保持原nominal副本。全部12ID始终各两slot，不能删去失败ID。每slot先对其有资格后缀全部decision和两动作取mean，再对24slot取mean，等价每ID权重1/12。两臂固定各128次Actor Adam，不按loss/原生结果挑checkpoint，不补拒绝/失败步骤、不改seed/老师/时刻/权重。

此处B增加了经过筛选的成功纠正信息，数据来源不同是唯一干预；不是同等独立经验数量，也不是无偏all-outcome RL。教师新增交互和资格检查成本单列，不用更多标签的优势宣称算法样本效率。A的重复nominal槽不冒充新增独立样本。

## 新恢复数据：先证明标签合格

FIXED_ASSIGNMENT已在任何新恢复结果前保存。源为T736已审计BC原起点12条完整deterministic历史；对每ID比较BC与其固定原teacher在同累计native count的pose，取严格正、双方尚未terminal的首次XY距离>=.01m。12项均有合法点；threshold是工程触发，不是安全margin。全部初态native/scene/goal及源NPZ/modelSHA已核。新BC prefix不同于T716旧B0 prefix，不能称旧5/18纠正集恢复合格；旧all18设计仍失败。

每条新native从原reset真实强制BC完整执行prefix，teacher同时从零carry重建自己的完整因果history；首次点后由同一teacher自主执行剩余原horizon。无source hidden移植、horizon重置、额外时间、换更早点/老师重试。compact9/replay50三项都按固定顺序执行，12fresh+12exact，全部prefix物理计入1,081,426physics上界，管理cmd另计。完整raw120/动作/clock/native积分/reward/density/owncarry/clipfloat32和精确重放独立审计。

全部12结果报告safe/collision/timeout/boundary/missing。只有实物safe、exact逐数组一致和独立audit PASS的suffix可充当标签；失败不是专家，也不使用其后缀动作做BC。任一工程missing/audit fail先真实全退、保error/raw/actual账并停止，不能对缺测填safe或悄悄fallback。完整结果中已verified的任务性失败才按事前规则回退nominal槽。

**唯一数据价值门：若BC原四个失败ID中没有任何一个得到合格恢复，则不学习两臂，记录NO_USEFUL_CORRECTION_DATA并结束。** 不是要求所有teacher都恢复，也不把通过此门叫新student成功。按此事前规则纳入所有合格后缀、对所有不合格用nominal fallback；不按后来的学生结果筛选subset，不复活T716或挑其5成功样本救。

学生拟合每份trajectory时从其实际reset开始重建自己的GRU，prefix的观测/执行动作影响carry并参与BPTT，但prefix不作教师标签。标签仅是成功恢复中teacher-owned实际执行clip-float32动作。复用T735既有内部平方/边界hinge动作loss，不把已经使用执行动作的T735描述为错误使用raw噪声。教师自己的hidden不输入学生，不缓存旧学生hidden。

## 固定最终验收与真实正负判据

A、B最终128step模型均完整验收原old403、exposed174、另24，共601起点，各55exact。从完整174提取原12训练和6开发指标，不另外重复同policy×同起点native。所有controls/B0/T698既有原件按SHA复用，不重新运行。

两臂全测可比较有限样本下的数据干预：逐ID gain/loss、collision/timeout/boundary，新旧相对B0及A/B的完整权衡，更新/teacher/native/墙钟/字节成本。B0基准为旧392/403、新92/174碰撞41；T698398core+14supp=412不同safe保留，不是412/407。完整BC起点old403/174此前MISSING，不把本研究A的128步成绩当BC未继续训练成绩。

不以中途12分数跳过不利完整面板。新能力工程标记仍为训练>=9/12、开发>=3/6、新174>=102、碰撞<=41；同时报告旧paired损失，不用总safe重新获得项抵消旧lost。方法机制增益还要求B相对A的paired改善；单seed、已曝光面板不能给显著性/未知地图/顶刊结论。

若A也进步，支持名义拟合/优化预算解释，不能全归因纠正数据；若B只改进训练但开发/完整新面板不改进，数据干预未过新能力门；若新改善但旧退化，仍是获取代价，未解决遗忘；若两臂均失败，停止这一固定设计，不追加第三臂/seed/权重或继续收数据填夜晚。全部拒绝或不学习也不是能力提升。

## 有界离线流水线（待实现/预检全部通过）

顺序：零更新来源/因果载荷/模型/worker/helper预检→本机Git精确snapshot+锁输入→唯一rootlaunch→12恢复+exact→恢复独立audit→数据价值门→新数据完整loader/ownership/三角色学习预检→A128 live-shadow→A独立128→B128 live-shadow→B独立128→A三面板及每块audit→B三面板及每块audit→核所有science/driver/helper/workers真退→stdlib finalizer汇总、model/raw SHA清单并结束。无并行science/audit/archive/source、无外网/heartbeat/周期任务依赖、无自动下一候选。结果相同policy按逐tensor/sigma和初态协议证明复用已消费验收，不能重复native。

每role正式Actor256（两臂各128）、discarded学习预检各臂1即总2，合计Actor258/Value0；拒绝、异常前actual calls均先登记。finite-difference额外gradient独立注明。新科学预算建议science18,600s、audit7,800s（不使用/增加旧18万science/1.8万audit上限），physics、cmd按实际固定jobs原step_cap与管理上界求和，最多1312最终science+24恢复，不含0physics worker预检。主预算及实际未知项必须在REGISTERED前精确锁定。

拟定主要上界：preparation600s、recovery600+audit180、两臂discarded学习预检900、A live-shadow3600+independent2100、B live-shadow6000+independent3300、两臂each old4031200+480audit/new1741200+360audit/24为600+180audit、每块close60、local-source180、final180；合计最坏约7小时17分（26,220s，含9块close各60s），必须按启动时完整剩余时间准入。实际真实数据seq长度/梯度预检超出上述上界就不启动/不训练，不通过缓存旧carry或省审计救墙钟。

资源仍Stage physical8..15/800%/Nice19/RAM8GiB/noSwap/CPUonly，7worker8..14、学习CPU15/torch1thread。Phase只进程资源metadata，冲突只停本Stage注册cgroup，deadline照走，不动他人。

存储：两个完整601+55exact结构上界各349,983,222B，另恢复raw/两臂actor+Adam/必要manifest。拟own832MiB，需最坏schema求和及真实预检。当前runs9,427,715,846B，原9.5GiB准入扣128MiB margin余638,613,754B不足832MiB。为保两臂完整比较，拟仅本组把准入提至9.75GiB（10GiB硬限/RAM8GiB/原件0删除不变），仍保128MiB margin；不把“硬盘实际够”当授权，也不删除/递归备份原件。远端source/raw备份DEFERRED，0新network/transport；完整本机原件保留，离线精确Git树和可恢复索引。

拟新夜间截止：2026-11-27北京07:30停学习含independent、08:15停native、09:00全停；各root/action更早absolute更严格。**未获此窗口、独立科学/审计账与9.75GiB准入授权前不做新学习/新原生科学launch。** 当前只有inventory和BC内核/协议准备；runtime适配、完整schema预留、真实0更新/学习/worker预检仍待完成。用户批准不是跳过这些门。

精确预算见BUDGET_PROPOSAL.json：physics上界45739314，正式管理含命令1448+零物理worker预检至多112=1560；全部原生1336条fresh/exact，exact不增加独立样本。schema raw含两个完整面板与新恢复716374888B，模型/优化器/日志reserve后823329640B<own832MiB。9.75GiB准入保128MiBmargin可容，原9.5GiB不容。新metadata inventory/interface已用旧账300s一次计，不在新账再次收费；夜间其余准备另600s上限。正式学习前逐真实seq步耗时重新验证fullworst，超限则停止而不延时/减审计。

预检发现并保留一个0native/0optimizer原拒绝：旧teacher原sigma元数据.05而BC/student为.2，通用loader在phash处拒绝。仅新独立adapter按固定模型path复制原config恢复teacher.05，权重/SHA/policyhash完全不改，student仍.2；本组全deterministic，依然保留各自density/tape审计，不以改原模型或忽略hash救预检。原PREPARATION_FAILURE与preflight.log保留，重做仅未消费的zero-update准备，计同一600s上界。

## 最终执行准备补记（注册前）

用户已明确授权本方案11月27日07:30/08:15/09时段、独立science18600/audit7800及9.75GiB准入，旧账不增。12来源、teacher自身原sigma身份、腐坏prefix红例、真实spawnworker加载两teacher且取消0physics、helper均PASS（修复后16.32s）；另实际名义BC单步live/shadow/independent及完整Adam恢复均PASS（23.67s，各1Actor/0Value），单步实测8.81/6.17/6.66s，按30%保守余量可容原A预算。此1次即两次预检额度中的A份，不重做；真实纠正数据audit后只做B的另1次三角色预检。每role预检仍总2，formal256，总258不变。相关PRELEARNING_KERNEL和固定调用记录锁输入。

回查补充：T603已做42历史mean/tail聚合（冻结父策略、不同可塑分支）；T613从34/49模型+freshAdam、43历史的合格恢复学习首步因旧动作漂移门拒绝；T645/T645r已做迭代恢复聚合，原远程读取失败和续接实际128live步/NO_NEW_VERIFIED_RECOVERY停止均保留。故“真实恢复后缀聚合”并非本项目未试过，也非原创。T740仅在已验证8/12的当前BC完整可塑GRU边界、固定新12 BC占用、无旧动作门、两臂相同128步、完整601面板下回答一次匹配数据价值问题，不复活旧root、不借原失败扩大本预算。

两臂若最终同policy/sigma，B同panel直接复用A既有audit，0重物理；若最终恰为BC，则复用T736已消费12起点/各exact原件，并仅执行该panel尚未消费任务。完整证据/新physics计数分开，重复行不冒充独立新样本。注册source/input/原子协议后不再改scientificcode；仅本root内部动态恢复数据/学习/结果按固定流水线写入。
