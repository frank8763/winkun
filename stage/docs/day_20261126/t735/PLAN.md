# T735：固定容量、可塑循环策略的新能力获取参考

状态：完整预检通过，用户已明确授权本组新时段，尚未科学REGISTERED或launch。用户于11月26日16时要求“下一项开始吧”；最初按原17:00学习/20:15native/21:00全停准备；随后用户明确授权本组19:00停学习/22:00停native/22:30全停。原准备action截止不变且所有预检已实际退出；无科学/审计/容量预算增长。真实kernel、完整存储数据、worker/helper及集成预检均PASS；仍须完成科学注册和精确本地source准入。

## 问题和解释范围

测试B0初始化、原部署容量和既有成功信息下，一个允许现有encoder/GRU/读出学习的单策略能否获得新能力。先不加旧保持损失，完整测量旧能力代价。与过去冻结head/从零MLP相比改变多项，因此属于工程获取正对照，不能作单因素因果归因、DAPG复现或原创算法。T698及所有旧模型/raw/失败原件保留，0删除；不部署传统控制、规划器、路点、教师、router或TaskID。

## 固定输入、容量与划分

- 初始化固定`stage/runs/t717_onpolicy_recovery/initial_sigma.pt.gz`，SHA256 `a1aade3ed7ea5530073fa324cecf84436ae821d26512d32d18e1a659e328c852`。
- 部署全部tensor2,783,560B不增加；既有87,780参数可塑，其中GRU37,248。mean/scale/compat_centers/compat_radii固定。中心系数及神经readout允许学习，既有径向读出仍计入容量。
- 训练12/开发6固定于原T732任务合同，训练来源为既有compact9/replay50三条完整成功轨迹；不使用开发6标签。逐源原history/carry、执行float32命令、奖励/native clock、完整初态/scene/goal及SHA已核。
- 不把两教师成功并集当成单policy12/12。原T668/T716教师恢复失败仍成立；这里仅用名义示范作训练辅助，偏离状态由学生自身真实回报学习。
- 全174及另24均已曝光同图任务；开发6只是本轮不入梯度，不能叫未知地图盲测。

## 唯一学习配方

固定seed20261126735；CPU float64，torch1thread，拟合仅CPU15，原生7worker CPU8..14；全部仅Stage8..15物理核/800%上限/Nice19/RAM8GiB/noSwap/CPUonly。Phase只查进程资源metadata，有物理核重叠则本Stage让步，所有截止照走。

1. **监督初始化**：原12成功轨迹等回合权重，256次全batch Actor Adam，lr3e-4、gradclip.5。内部执行命令点平方误差；边界用`relu(1∓mu)^2`可行集hinge。它是执行动作监督代理，不是示范Gaussian密度，不保证闭环成功。
2. **自身闭环RL**：12固定轮，每轮原12训练起点各2个独立固定种子，即24fresh，另6exact；全回合从原reset，原horizon、原动作/奖励/终止不变。新seed为[20261126735,round,position]，不复用从零TD3的学习数据。
3. 每轮4次PPO Actor+4次Value Adam，clip.2，sigma固定[.2,.2]；原native gamma=.999966667222216，完整MC回报减独立Value，并在该轮所有decision上冻结/标准化优势。PPO采用既有增强混合raw/边界密度；不声称这是全部float32命令的离散PMF或精确安全成功率梯度。
4. Actor每次更新额外加入`.1*.95**round`乘原12示范执行动作损失，示范不进入on-policy分母。无旧KL/旧保持/旧任务接受回滚；Value184→64→1仅训练用，lr1e-3，使用更新前当前carry的detached特征。
5. 每次Actor step由真实reset重算完整因果观测序列，跨全序列BPTT；不缓存旧hidden、不移植教师hidden、不detach burn-in。按回合backward累积后统一optimizer step。对原径向读出使用数值核验过的逐块重算控制内存；任何稀疏支持计算优化须先通过原前向与梯度对照，不改变模型或任务。

正式每角色Actor304次=BC256+PG48、Value48次；已执行独立准备每角色Actor2/Value1次，合计上限306/49。live/shadow/independent分别登记，旧Actor4096等计数不增加。83次准备backward另行记录，零native；后续纯算子基准的梯度和耗时也计入同一900秒准备额度，不产生optimizer更新。

## 验收与停止

只验收预先固定的最终round11模型；不按中间分数选checkpoint。

完整旧403、新174、另24确定性原生验收及固定exact，完整数组/carry/初态/source SHA独立audit。训练12/开发6结果从完整174按ID提取，不重复跑同模型验收。分别报告safe/collision/timeout/boundary及B0原392安全ID的丢失和重新获得。

工程获取门：训练≥9/12、开发≥3/6、新174≥102safe且collision≤41。它不是统计显著性或论文录用线。另列联合标记：在获取门基础上，B0原392safe最多丢4个；新获得旧失败ID不能抵消丢失。旧门不达标也完成新验收，不能以拒绝部署代替能力进展。过门也无自动模型晋升或下一候选。

任意真实工程失败先停完本注册science/driver/helper/workers，保error/raw/实际账。仅原deadline内尚未消费的块有最小修复资格；不重消费学习/物理，不复活旧FAILED。任何面板未完整audit即provisional/missing，不补成算法negative。

## 完整预算与准入

数据最坏596,109,882B，含原件模型/边界optimizer状态/metadata结构上界706,210,362B；own704MiB=738,197,504B。保持全部原件，不保存每步optimizer副本；独立audit从B0重建全部更新并核每轮完整状态hash。部署13个阶段模型与三个边界状态保留，不靠删除腾空间。

global9.5GiB准入+128MiB余量、10GiB硬上限/free40GiB不变。准备已独立保守计900science秒一次；不重复计费。旧campaign剩余science约9833秒、audit约3941秒，注册前须实读账，不能以本估计代替硬检查。

初拟main上界：train3500秒、old4032800秒、new1742400秒、另24650秒；audit分别1500/360/300/180秒，每child60秒收尾，local最终分析180秒及注册/本地source180秒；约3小时25分。**train3500是否足够必须结合实测计算成本决定；不足就不准入，不能压低上界硬启动。** 原始完整256BC的单步实测约24秒，使未优化版本明显不准入；精确支持裁剪基准26.33→2.44秒、全部12前向张量相等、梯度最大差0，0optimizer/0native，已保存READOUT_BENCHMARK；不能把已经做完预检当正式训练可启动。

真实worker零步加载/cancel、helper注册组、输入/源码/协议锁定、全历史root/unit/PID强守卫、精确本地Git tree、整轮科学/审计/存储/时段预算全部通过后，只启动一次。网络source/backup为DEFERRED，0请求0transport；没有外部heartbeat或断网依赖。离线driver顺序完成全部child，独立finalizer等实际退出后结论，不自动接下一实验。

原17:00学习截止无法容纳train3500，故原时段NOT_ADMITTED。用户已另行明确授权这一组19:00学习/22:00native/22:30全停，按该新时段重新准入；不延任何已消费或旧失败action，不自动接下一组。文献及明确限制见[PRIMARY_REVIEW.md](PRIMARY_REVIEW.md)。
