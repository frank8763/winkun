# T738：仅重置Actor Adam状态的阶段转换对照

状态：完整代码及零更新合同已准备，尚未REGISTERED或launch。用户已明确授权本组20:00停止学习（含独立重演），原22:00native/22:30all与资源总cap不变；真实梯度预检待执行。没有自动延长时段、增加campaign预算或恢复T735失败块。

## 要排除的解释

T736完整审计表明BC同12起点safe8/12，而第一4次RL Actor更新后的模型0/12；T737同一24history前向显示PPO组合经验目标、示范拟合均变差。原BC256步和后续RL共用Actor Adam，存在阶段转换状态的候选解释；尚未确诊原因。

唯一新变量是Actor Adam状态：从相同BC边界actor/value参数开始，清空Actor一阶/二阶moment和step，保持完全相同超参、参数顺序和其余训练定义。reset同时改变moment、预条件和bias-correction时钟，不能细分成其中一个因素。Value参数与optimizer保持原BC状态，不重置。反证和既有reset工作见[PRIMARY_REVIEW.md](PRIMARY_REVIEW.md)，不声称算法新颖或必然改善。

## 固定资产和控制

- BC模型`stage/runs/t735_plastic_acquisition/train/bc_model.pt.gz`，SHA256 `dd927d613b2f8cd5ab92668affc2e41536668afbda89227506f8bd91a73a8db5`。
- BC完整边界`bc_state.pt.gz`，SHA256 `10a2a74d5bfd974eeb9b303bce21cead37a2f1257e043322c682cc2b4e10ef26`；其中Actor Adam各step256，Value及其optimizer原样。
- 原控制model0 SHA256 `ade06ce91864637420aa68e63239014eba8d26d7482d322ccbfaad53a126a4e7`和T736确定性0/12及BC8/12直接复用，不重复原4步训练或原生验收。**原控制训练独立audit保持MISSING**，新分支审计不修复原控制。
- 相同T735首24条underBC随机完整历史、同12示范原件，现有SHA/source/初态/密度/carry合同复用并重新核验。共享数据是实验配对，不是独立训练seed；不新采训练physics或教师标签。

## 学习和验收

保持原87780可塑参数/GRU64/全部署tensor2783560B、固定几何buffer，原actor_lr3e-4/Value_lr1e-3、gradclip.5、PPOclip.2、sigma.2、原native gamma与完整MC回报、优势归一化、完整当前history BPTT和demo=.1。

新分支固定只做4Actor+4Value Adam，每role独立live/shadow/independent；正式前discarded预检每role1Actor+1Value，共每role5/5上限。没有BC重训、学习率/权重/seed搜索、目标更换、接受回退或旧保持项。旧4096/旧Value及transportcap不增加；新更新有独立预算，不算过期T735剩余训练或补审。

每次Actor更新后的PPO损失、demo损失、组合loss、增强样本KL、latentGaussianKL及clipfraction均只前向记录，不据此选择中间checkpoint；最后第4步为唯一验收模型。固定12原起点12fresh+12exact，原reset/horizon/动作/owncarry/scene/goal语义，原生worker+独立完整载荷audit。0采样噪声部署，**本项仅24条新science（12fresh+12exact）**；T736控制原件复用，exact不是新独立样本。

主要判读为最终safe及BC原8成功的paired丢失，与原保留Adam控制比较。若经验目标和闭环均改善，支持状态交接是这次退化的贡献因素；若只有代理改善，说明代理—部署缺口仍在；若均不改善，该解释不获支持。不按结果追加中间模型、LR或权重。不直接声称旧403/新174门、泛化或遗忘解决，无自动模型晋升。

## 已完成与待完成

零更新合同已实际核验：BC actor完全一致、Actor Adam为空且超参与原一致、Value与optimizer不变，首24完整stored payload/carry/density校验，起点ratio≈1、KL0。实际18.38秒，0梯度/0optimizer/0native。原第一次packed NPZ读取接口错误发生于检查阶段，原源码/error保留，使用既有canonical arrays解码仅继续未执行检查，不涉及学习重消费。

真实梯度预检尚未执行：需新时段授权后做1/1各角色、完整resume及三份完全一致、真实worker零步加载和helper cgroup。未通过则不注册。源码/协议/输入SHA锁定、全历史强guard及精确本地Git tree必须先完成；仅本机离线driver顺序执行训练→训练audit→冻结验收→行为audit，finalizer等实际science/driver/helper/workers/unit全退后汇总。断网可运行，无外部周期任务。

## 完整最坏预算

- 准备总额度300science秒已独立保守登记一次，含上述零更新合同及待授权真实预检，不再重复charge。
- 新分支train600秒（含live+shadow）+independent audit300秒；冻结验收600秒+audit180秒；两个child各60秒收尾；注册/本地source180秒；最终汇总180秒。包括尚未执行的准备按整300计，完整最坏**约41分钟**；formal+audit均在学习截止前完成。
- 新physics上界1081426，science24+管理14=38cmd；train0physics/0cmd。部署worker7个CPU8..14，管理/学习CPU15、torch1thread；Stage八physical8..15/800%上限/Nice19/RAM8GiB/noSwap/CPUonly。Phase仅资源进程metadata，冲突只暂停本注册Stagechild，deadlines不延、不动他人。
- 原件数据/模型/checkpoint/输出结构上界61,497,212B，own96MiB/child48MiB；global9.5GiB准入+128MiB余量/10GiB硬/free40GiB不变。旧模型/raw/errors0deleted。
- 本组science新增上界1380秒（train600+eval600+final180），audit480秒，均从实际剩余campaign扣；不增加原总cap。旧控制学习不重演、T735FAILED及过期deadline不改。
- 注册时取rootnative=min(明确授权22:00,现在+2100秒)，rootall=min(22:30,现在+2400秒)，各child从严；不滚动延期。source/主要证据remote备份DEFERRED，0请求0transport，原件本地完整保留。

**本组已获明确时段授权**：今天20:00停止全部学习（含独立重演），原22:00native/22:30全停与资源总cap保持。真实预检/预算/源码与全流程准入通过后唯一launch；原T735等所有更早失败deadline不延。
