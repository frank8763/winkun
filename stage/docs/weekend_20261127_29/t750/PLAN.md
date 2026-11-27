# T750 真实接管状态上的冻结探索与学习信号资格

周末授权T749负结果后的一项零更新资格试验，非另一条树规则。T749持续65–67秒仍四项全timeout/越界，停止固定双策略规则修补。此项不改入口、权重、动作映射或horizon；只在原T749同接管状态后用既有R50头的固定sigma[.05,.05]独立Gaussian raw探索，原clip→float32执行，prefix完全真实重放并全计物理。R50从reset沿完整实际观测重建owncarry，不清零、不移植normal隐藏状态。它是训练条件恢复诊断，非runtime teacher、部署router新成功或单策略18项验收。

固定T749原training3，第四development仅后续验收不用于本采集；每项2条件独立peer，6fresh+6exact，seeds=[20261127750,condition_index,peer]。当前已有三项确定性失败原件按SHA复用；全部source由已冻结2m谓词的首进入索引确定，不依据新样本选点。原horizon/完整安全史保留，不换teacher/seed/sigma、不加轮数。所有typed arrays/owncarry/raw/atom-density/forcedprefix/实际native/reward/初态/scene/goal/SHA与exact独立审计。

预先声明未来一条候选的辅助目标，仅用于资格诊断，native reward原字节保持不变：H为进入时原剩余native，d_e为进入range；q_t=clip((d_e-d_t)/max(d_e,.3),-1,1)，A=sum(n_t*q_t)/H，其中n为该记录动作实际native次数，距离为可部署left-endpoint输入；首记录越界起用q=-1补足余下H，collision在实际terminal之后余下H用-1，完整safeGOAL之后余下H用+1，flag吸收；不改变物理执行或原生终止。Y=完整原门safeGOAL，B=任一原collision/适用边界，G=Y-B+.25A。A在[-1,1]。行政截断拒绝，不假造补尾。

此non-telescoping occupancy辅助有偏于近目标停留、可能不利暂时远离。反例：必timeout且A=.8的策略得.20；10%GOAL/A=1、90%timeout/A=0的策略得.125，后者真实成功率更高却目标更低。故不叫安全成功概率或policy-invariant shaping，更不能仅凭A上升认定学会。所有三项两peer差异|G1-G2|>1e-9才记存在可用辅助差异，否则停止此固定采样/目标合同，不扫权重/seed；此门只证明信号存在，不证明梯度正确或可学。pilot不用于后续更新，避免对自身样本选择后训练。

下一真正RL最多一候选：冻结normal/GRU/原几何，仅20198param recovery replay-head，完整episodic score使用独立peer基线、每新batch一次更新；每task g=.5*(G1-G2)*(sum_logscore1-sum_logscore2)，三task等权，禁止按实现active长度再除或batch依赖标准化冒称此估计量。新的真实梯度/有限差分/三角色Adam/回滚/源码预算/完整剩余存储必须另立协议预检，不由本资格门自动训练。后续至少原4确定性完整safeGOAL新增与全部得失，不把噪声样本当确定性能力，不声称旧403保留。

本项0Actor/Value/optimizer/RL；max769344physics、32cmd（预计29含3预检）、science1000/audit300，own32MiB/child24MiB。原单策略payload结构1360B/decision+4488固定，所有12fullraw+metadata完整最坏应<32MiB，实际正负fixture验证。main450/audit150/close60/prepare300/final90、注册后native25min/all35min及周末更早绝对从严。Stage合并slice8..15/800%/8G/noSwap/Nice19，7workers8..14；9.95GiB准入+128MiB余量/10GiB硬限/free40GiB/0原件删除/remoteDEFERRED。全部T749科学/driver/helper/finalizer真退及SHA后才正式准备，注册source锁定后不改。
