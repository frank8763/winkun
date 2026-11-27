# T751 真实接管状态上的因果终止记账与恢复头策略梯度

状态：周末全权授权内独立实现，尚未REGISTERED/launch。T749固定树0/4失败和T750冻结探索0/6均保留。T750三个peer的G差异约0.00086/0.00155/0.00098，只证明有偏辅助信号非恒定，不证明可学/恢复成功；不把pilot用于正式更新。

## 唯一机制和科学问题

保持T749终止承诺与入口，normal T743固定，R50初始化的20198参数replay-head可塑，原GRU/encoder/几何/其余读出全部冻结，sigma[.05,.05]不变。直接在固定训练3的实际normal-prefix诱导状态上学习恢复，不再修距离、驻留、次数、老师、权重或seed。每轮3条件各2独立完整native/精确重生，16轮，各新batch只一次更新；新数据seed=[20261127751,round,condition,peer]与pilot命名空间独立，不选择种子。没有PPO复用epoch/Value/teacher/监督混合。原native reward、碰撞、完整安全历史、goal、动作域、horizon均不改。

正式目标复用已预声明T750的G=Y-B+.25A，A为duration加权的left-observation接近占据量，首记录unsafe后吸收补尾，完整safeGOAL之后补+1；bias/counterexample见T750计划和周末主文献review。训练只优化此明确有偏的技能辅助目标，不能称优化真实成功概率或创新算法。真正验收为完整确定性safeGOAL。

**梯度度量进一步明确**：实际随机节点是保留的未裁剪raw Gaussian，再由原clip→float32→native确定变换。学习使用这些raw samples的Gaussian score，不在已裁剪endpoint计算Gaussian密度，也不把旧trace中的CAPG tail logp当raw logp。这样不需要将float32内点的概率质量误当连续执行密度；保留现有CAPG trace并独立核对，作为另一分布合同。全头变量对固定obs-history的mean导数，raw sample和return stop-gradient。

单条件两独立peer估计g=.5*(G1-G2)*(S1-S2)，3条件等权，S为相关latent抽样的score之和，无实现长度归一或batch依赖advantage标准化。对已记录边界unsafe，G/Y/B/A从该decision-start状态起全部吸收，之后抽样没有该目标的下游cost，所以只剔除**首次unsafe观察及以后**的无关score；导致首次unsafe的前一动作仍计。碰撞在终止hold发生，仍计该hold；safeGOAL/安全timeout计完整suffix。完整native继续到原终止，不能用吸收记账截断物理。有限停止时刻的score期望为0，独立peer交叉项为0；这是标准causal score estimator，不是10cm子段回报，也不省略未来可能影响该G的动作。目标和score边界要有实际source/有限差分/反例预检。

fresh Adam(lr=1e-4,foreach=False,fused=False)、未截断梯度先计hash/norm，再norm≤1更新。无接受线搜索/学习率/权重候选网格。16正式Actor/role上限，0Value；真实preflight各role一次丢弃Adam后总17/role，保留更新最多16。每轮live-shadow状态/梯度/完整Adam位一致，独立audit从原R50+freshAdam按所有本轮新raw重建全部formal，不能只查hash文件。若新batch所有peer差异≤1e-9，没有学习信息则不动Actor/Adam并停止剩余轮；不重采，不加轮数；单个zero pair只贡献0。非有限、来源或精确性失败按工程失败保存，不作算法负结果。

## 部署验收与判据

最后已注册预算断点，不选最佳中间模型。如果没有更新或最终完整hybrid policyhash精确等于T749原系统，则直接复用原4+4/audit并记本项验收0新physics/0cmd，不重复已有native。部署仍为同T749双神经终止承诺系统，恢复权重替换为最终学得头，normal文件/源码和GRU冻结hash保持。原四起点train3/dev1完整4fresh+4exact（旧T7490/4按SHA复用），所有完整初态/scene/goal/normal-prefix/两owncarry/树/原native事件与积分独立audit。至少1项新增确定性全程safeGOAL且0collision、源审计完整才算局部能力资格。随机样本GOAL、G或A上升、少越界、loss下降、非零梯度均不代替此门。原14、old403、新174、布局72、other24未测必须说清，不能拼旧分数或称遗忘改善。双模型至少5,563,220tensorB，非原single-policyfixedcapacity。

若本学习机制完整失败，停止该固定机制，不调头/权重/seed/轮数。只有本质不同、能被已有结果支持的另一假设、独立完整预算和预检，可按周末max2机制/6协议另立；不能用不同可塑性名字默认获得信息。

## 前瞻精确复验存储合同

本轮新fresh保存完整原生raw（forcedprefix+owncarry+Gaussianraw/atom/proposal/真实物理+积分+所有typed arrays）。每次exact仍消耗真实完整native，返回全部数组逐字段比较dtype、shape和逐字节values（含signedzero、禁NaN），另保存actions/nativecounts/endflags紧凑原件与精确比较收据。收据保留全array逐字段dtype/shape/nbytes/bytesSHA、全arraydigest、完整每hold native witness向量的hash/长度、终态积分、model/task/seed/原fresh路径；fresh canonical原件完整保留。独立audit对fresh完整重建，验证receipt描述、exactcompact实际字节和所有row/积分一致；不声称每exact另有fullNPZ。受控mismatch必须保留完整失败payload，预算预留一个最大full failure。旧任何raw和原文件不改不删，不靠平均压缩率。

model16个完整Actor+Adam断点，每个按torch未压缩序列化＋deflate最坏扩张<3.25MiB预留。三角色只保留一套正式模型和精确状态/梯度hash，独立audit实算全部角色，不重复存三份相同模型。无模型删旧/去掉已生成原件。fullfresh/compactexact/checkpoints/metadata12MiB/failurepayload/临时文件结构上界应<own192MiB；必须真实预检逐字段布局、序列化与失败注入/收据损坏拒绝，通过才能注册。

独立science5000秒/audit2500秒、最多12,822,400physics/240cmd（预计233含5预检），旧Actor4096/旧transport不增。准备600一次，train2700+audit1800+close60→deploy450+audit180+close60→final180；注册后learning90min/native105min/all115min更早从严，周日07:30/08:15/09:00绝对不延。所有学习独立审计也在learning截止内。Stage合并slice8..15/800%/8GiB/noSwap/Nice19、7nativeworkers8..14/部署1thread。global9.95GiB准入+128MiB余量/10GiB硬限/free40GiB；当前可准入约201MiB，own192MiB，足额再注册。全T750/root/driver/helper/finalizer/repairunit强guard、actualPID与SHA完整核验；localexactGit/tree之后唯一启动，remoteDEFERRED，0原件删除，离线pipeline顺序收尾，无在线心跳执行依赖。
