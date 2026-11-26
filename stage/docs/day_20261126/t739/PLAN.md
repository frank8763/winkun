# T739草案：当前循环策略的接受前更新控制资格

状态：**KERNEL_IMPLEMENTED_ZERO_UPDATE_CONTRACT_PASS_NOT_REGISTERED_NOT_LAUNCHED**。用户已要求“继续推进”。内核/控制器/离线finalizer已实现，零梯度/零optimizer/零native合同实测19.20s通过；真实梯度及三角色预检仍待本组新学习时段授权。没有科学注册或启动。原20:00学习（含independent）/22:00native/22:30all及更早action保持，不延T735/T738等旧job。

## 为什么不是再换一个权重

T738仅reset Actor Adam后，同12训练起点从原保留Adam0/12变7/12，相比BC8/12仍丢3得2且有2碰撞。第一次实际Actor step就使组合loss恶化、KL约.15；不只末尾4步累计结果。因此下一变量是**是否接受过大的更新提案**，其余BC参数、reset Adam、数据、loss、lr、4提案数全部保持。

## 先承认已做过什么

T210已经发现步后early-stop无法限制首个大步；`native_update_guard.py`实现过参数缩步和完整Adam回退。T211随后真实在线接入完整batch代理改善、行为KL、旧父锚点约束并执行：旧七项保留，但原LEFT两组各0/16，后两轮没有接受。T216移除旧保持项、仍保留行为KL/目标改善/回退，8训练回合无新LEFT安全到达。这些原结论不改，不把接入guard本身叫新方法。

T674投影数学正确但非线性代理下降；T678出现样本代理改善而原生旧能力丢失。因此以下接受门仅是**优化资格检查**，不会继承全局安全、确定性成功、旧任务保持或真实单调回报保证。若有限数据门通过但闭环仍退化，必须报告代理不足，不能继续抬高门的宣传。

本次与历史任务不同：已经有同一当前BC在12训练起点8安全的原生见证，以及reset裸Adam的7安全匹配控制；可在同一数据/状态检验guard是否改善当前学会能力后的首块更新。只比较这一个变量，不重复旧T211/216数据或修改它们的FAILED/终态。

## 拟定的唯一机制

从原BC边界的相同actor/value开始，Actor Adam reset，其余与T738相同。固定T735第一批24underBC随机完整历史、原12成功示范、原reward/MC/Value/归一化/PPOclip.2/demo=.1/GRU完整BPTT和lr。

每个提案保存全Actor state和完整Actor Adam moment/step，用同一梯度产生一次Adam提案。固定最多4个提案，不按接受数补提案；所有实际step包括拒绝均计调用数。原T738裸提案路径作为既有控制，**不重新执行**。

对每次提案按固定`[1,1/2,1/4,1/8,1/16,1/32,1/64]`检查候选参数，接受首个同时满足以下有限数据条件的候选，不按原生结果挑因子：

1. 同一冻结优势、同一24history及原12demo的完整Actor组合loss，较本提案前下降至少1e-8；所有量有限。
2. 相对固定BC行为策略及本提案前策略，在同一完整因果history上分别从每份模型自己的零carry重建输出后，对每个训练ID（两回合按decision加权）的raw latent Gaussian KL均值均不超过.01。采用同一个固定δ=.01，不在结果后调阈值；逐ID门避免全局均值掩盖某一任务大幅变化。固定sigma.2时它有闭式；是coarsening之前的latent比较，不使用T210旧“截断后重采样”KL公式冒充当前“采样后裁剪”密度。此门仍不限制每个状态，更不限制新部署占用，可能阻碍有益学习，所有拒绝必须报告。

标称lr和Adam公式不变，回溯是本优化器的一部分，不是按任务结果扫lr。缩步接受时保留该提案的moment/step，表述为受控Adam参数位移，**不是完整TRPO自然梯度**；全部拒绝或评估异常则参数与moment/step一并精确回退。固定buffer必须逐字节不变；绝不能对整state_dict盲目浮点插值导致中心/半径变化。对每一尝试记录loss、KL、因子和接受理由。

Value的4次更新与T738定义一致，仅训练用；不得把Actor拒绝偷换成少计optimizer调用。最终为第4个提案处理完毕后的状态。无中间checkpoint选择、旧403native硬拒绝、teacher切换或运行时规划器。

## 必须先能被反例推翻

内核预检至少验证：有限差分下降性/当前梯度约定，首个裸大步红例，接受/全拒绝/非空Adam异常三种完整状态回退，buffer不变，当前GRU完整carry与前向一致，以及三角色独立重建。当前还没有执行这些新检查。若初始方向在最小有限因子仍无改善，停止本设计，不自动放宽KL/改善阈值或延长因子列表。

若全部提案拒绝，零接受是资格失败，返回BC不会被记作能力提升。若最终actor/policy逐tensor及sigma与既有BC完全相同，直接复用T736的BC验收与audit，不重跑已消费native；仅optimizer状态差异不能伪造新导航候选。若有接受且经验目标下降，但确定性闭环不改善或碰撞增加，说明局部更新控制不足；不能靠继续拒绝把它叫解决遗忘。

## 验收和推进门

首先匹配T738的同12原起点确定性12fresh+12exact，BC8/12、裸reset7/12的原行为证据直接复用；固定最终模型、完整payload/carry/scene/goal/native/reward/exact/audit，逐IDgain/loss/collision/timeout/boundary。

主要比较是这项资格试验的能力与代价，不只meanKL变小。建议局部能力推进标记为：safe至少9/12、collision为0、BC原8成功最多丢1项；这只是工程目标，非显著性。若保留8/12而无新增，记为更新稳定性证据，不能叫新能力或遗忘解决。若只有7/12则根据paired得失和碰撞如实报告，没有自动准入长训练。

本12是已曝光训练起点，不含开发6/旧403/完整新174，不能称泛化或完整保持门。只有得到有价值的局部候选后，另行计算完整开发与新旧验收预算；不得用此候选继续扫开发任务或声称已可投稿。

## 尚未准入的执行成本

回溯每次需要当前完整history前向，最坏4提案×7候选×三角色，不能沿用T738裸step210秒来估计全流程。先用实际单提案资格预检确定runtime/RAM、每项梯度/Adam及shadow/independent新账、完整source/storage/physics/audit等上界，再决定是否能在原20:00学习截止前全部完成；不够就只保存本方案。当前只完成文献/源码/原结果复盘，无新fit或native。

原件全部保留，CPU8..15八physical/800%/Nice19/RAM8GiB/noSwap/CPUonly，Phase只资源metadata、冲突只让本Stage，global9.5GiB准入+128MiB余量/10GiB硬/free40GiB不增加。T738完成后实际剩余science约4842s/audit3752s、磁盘准入余量约665MB，均须注册时重新读实际账。本草案不授权超过剩余额度或新增时段。

文献和已有反证见[PRIMARY_REVIEW.md](PRIMARY_REVIEW.md)。

## 2026-11-26执行版本与准入预算

实现位于`stage/experiments/t739_accepted_step`。零更新合同已核24完整history/12demo与owncarry/payload；固定BC参数/Value精确、初始KL逐ID均为0。完整36序列候选前向实测4.56s；非空合成Adam的全拒绝、异常恢复和1/4参数接受事务通过，0真实optimizer调用。前向速度不能替代真实三角色学习预检。

最终锁定合同以本PLAN为准：下降至少1e-8，逐ID按两条rollout的decision数加权；逐ID对固定BC和preproposal两个KL均<=.01；四次提案机会，无拒绝后的额外补提案。PRIMARY_REVIEW中的1e-10和拒绝后停止是审查时草案建议，未执行；本实现保持本PLAN事前1e-8与固定四机会，不在结果后更改。全异常先完整回滚后抛错、结束作业。

只在得到本组明确学习窗口且真实预检通过后唯一launch：每role预检1Actor/1Value，正式4Actor/4Value；新各5/5，拒绝也按实际Adam调用计。有限差分额外gradient独立注明，不混作optimizer更新。无新在线训练rollout；复用原24条已消费数据。仅最终不同policy做12fresh+12exact；全拒绝或逐tensor/sigma同BC直接复用原BC行为audit，0重物理。

最坏准备总600s（其中零更新实际19.20s已计同一上界，不能再重复600）；正式live+shadow1200s、independent660s、评估600s、行为audit180s、两块close120s、source准备180s、final180s，总3720s=62min；注册另保守all3300/3600秒上界。当前science正式/source及final保留2160s、audit840s，完整fit/live-shadow-independent均必须在本组学习绝对截止前。

own128MiB/child64MiB，结构raw上界78,274,428B；已用runs9,401,354,498B，本轮+128MiB margin仍低9.5GiB准入，10GiB硬限/RAM8GiB/free40GiB不变。旧模型、raw、失败0删除。只本机离线顺序运行；远端DEFERRED、0网络请求/0transport。

原T738授权是仅本组且20:00结束学习。当前T739完整最坏不能在20:00前结束，因此请求仅T739学习含独立重演改至今天20:45；22:00native/22:30all不延。2026-11-26用户已明确授权上述T739时段，真实预检PASS且剩余最坏预算准入后唯一launch。不自动接后续方法、seed、权重或任务队列。

2026-11-26真实预检PASS：145.21s，gradient有限差分一致，live/shadow/independent完整state一致，各1Actor/1Value独立计；原裸提案loss.0930886、逐ID最大KL.193859拒绝，1/8处loss-.00292216、逐ID最大KL.00305112接受。非空真实Adam拒绝/异常完整回滚、实际worker取消0physics、helper均PASS。正式仍固定四提案，全部最终结果独立报告。
