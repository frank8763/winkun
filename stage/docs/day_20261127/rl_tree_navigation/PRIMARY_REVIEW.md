# RL 主导的小型决策树：原始来源核查

2026-11-27。仅文献与文字建议；未注册或启动新 science。

## 结论

建议先准备**零学习的双分支结构诊断**：冻结 T743 normal，唯一固定的 T712 replay50 作为 recovery **候选**，只由可部署的因果停滞条件触发，并明确恢复退出与交接。树决定何时调用；连续动作仍由学习策略产生。它比立即新 RL 更快回答：候选能否在 normal 实际前缀后脱困，切换是否伤害原来成功的行为。结果有价值后，再独立提出有界 recovery RL。

T743/T712 含监督修正，零新学习 pilot 不能叫新强化学习算法。T712 起点成功不等于可从切换状态恢复，T716 的 5/18 条件恢复反证仍有效。两个模块增加部署容量；此 pilot 不能声称同容量抗遗忘，也不能声称单策略遗忘已解决。

## 四项原始来源与阅读范围

### 1. Thananjeyan 等，Recovery RL，RA-L 2021

[论文 PDF，arXiv:2010.15920v2](https://arxiv.org/pdf/2010.15920v2)。实际读 pp.3–5 的 IV-A–D、Eq.IV.1–4、Algorithm 1 及实验任务定义；超出摘要，未完成全部补充实验复核。

方法把 task/recovery policies 分开，以状态及 task 拟议动作的 learned safety critic 超阈值触发恢复；恢复最小化未来违规风险。离线违规数据初始化 critic/recovery，随后 task、recovery、critic 均可在线更新。作者包括 model-free 与 learned-dynamics MPC 恢复。安全论述依赖 critic 正确且 recovery 确实降低风险。[方法与条件](https://arxiv.org/pdf/2010.15920v2)

适配判断：借鉴目标分工与显式触发；Stage 的停滞门、冻结 normal、恢复进展目标都不同，不能称完整复现。只防违规可能长期不前进；论文不证明 Stage 脱困、到达或停止安全，也不构成引入 MPC、地图、路点的授权。

### 2. Recovery RL 作者实现

[abalakrishna123/recovery-rl](https://github.com/abalakrishna123/recovery-rl)，README 明确对应论文。读取时 master 为 `084c968538850e82776564e07b9dcdffca369936`。以下源文件与该 commit 原始字节比较相等；只读文本，未安装、导入或运行。

- [experiment.py#get_action，L508 起](https://github.com/abalakrishna123/recovery-rl/blob/084c968538850e82776564e07b9dcdffca369936/recovery_rl/experiment.py#L508)：先取 task action，经 critic 门选择真实动作，返回提案、执行动作及 recovery 标志。
- [experiment.py replay，L410 起](https://github.com/abalakrishna123/recovery-rl/blob/084c968538850e82776564e07b9dcdffca369936/recovery_rl/experiment.py#L410)：task/recovery replay 的 action 语义不同；task action relabeling 属于原文 alternate-MDP 定义。
- [qrisk.py，L138 起](https://github.com/abalakrishna123/recovery-rl/blob/084c968538850e82776564e07b9dcdffca369936/recovery_rl/qrisk.py#L138)：model-free recovery 最小化双 safety critics 的较大值；读了 critic 更新与该分支。

适配判断：Stage 应分别记提案、实际动作、分支与触发/退出原因，不能把被替换动作视为 normal 真实执行的 on-policy 动作。首项无需新 safety critic，避免同时引入其数据覆盖与校准问题。作者实现的 MPC 分支不移入本方案。

### 3. Ahmad 等，Adaptable Recovery Behaviors in Robotics: A BTMG Approach for Failure Management，2024

[论文 arXiv:2404.06129v2](https://arxiv.org/html/2404.06129v2)。实际读 III-A–C、IV-A–D、V 的任务定义：BT 语义、参数学习、假设、恢复基元、planner 边界及五种情景；未复现机器人实验。

以 BT/Motion Generators 表示常规与恢复技能，用 Bayesian Optimization 学习技能外部参数；假设失败类型已知，且既有基元参数空间存在解。实验是插销装配；恢复改变环境后，有的情景还需重学生产技能。文中讨论 planner，不能删除前提再声称支持通用导航恢复。[方法与假设](https://arxiv.org/html/2404.06129v2#S4)

适配判断：BT＋学习恢复参数本身不是本项目的新贡献；恢复技能可解性仍待验证。Stage 没有因库存存在多个模型就自动获得可靠 recovery expert。只借鉴技能合同与分支语义，不引入其 manipulation 基元、world model 或 planner。

### 4. BTMG 作者维护的 SkiREIL 框架

[matthias-mayr/SkiREIL](https://github.com/matthias-mayr/SkiREIL)，读 README 方法说明与 [SkiROSPolicy 实现](https://github.com/matthias-mayr/SkiREIL/blob/e2ed28c409d44e2326369d2499996e35ea15296f/include/skireil/policy/skiros_policy.hpp#L230)。读取时 main 为 `e2ed28c409d44e2326369d2499996e35ea15296f`，该源文件与 commit 原始字节相等。

`next` 把参数、机器人状态与时间传给技能服务，再由 BT 响应生成 motion-generator 配置；`set_params` 重新开始技能，随后 tick。README 描述 BO 技能参数策略搜索及 planning/knowledge 集成。它是参数化技能执行框架，不是现成的 Stage 两动作神经恢复控制器。[实际接口](https://github.com/matthias-mayr/SkiREIL/blob/e2ed28c409d44e2326369d2499996e35ea15296f/include/skireil/policy/skiros_policy.hpp#L230)

限制：本轮未确认 2024 recovery 论文逐情景的独立公开复现包、commit 与配置，不能把 SkiREIL 冒称为该论文完整复现。Recovery RL 官方 project 页请求超时；方法结论依据论文方法全文片段及作者源代码，不依赖该页摘要。检索在这四项来源处停止。

## 当前 Stage 证据

只读既有 Markdown 汇总，未读模型或轨迹数组：

- [T743 核正](../t743/VERIFIED_FINDINGS.md)：容量2,779,660 B；旧403/source7全保；已曝光 new174 为82安全、51碰撞、41超时，布局72为28安全、28碰撞、16超时（布局来自 T746 对照）。有限开发结果，不是泛化证据。
- [T746](../t746/FINDINGS.md)：76安全、53碰撞、45超时，旧保持但新任务退化，布局仍28/72。审核 PASS 不等于科学机制通过。当前已结束，无自动下一项。
- [T712](../../day_20261124/t712/FINDINGS.md)：replay50 已知旧403丢23、source7为6；额外拟合是监督 readout 对照，不能改称新 RL。
- [T716](../../day_20261124/t716/FINDINGS.md)：真实强制 B0 前缀后预定教师续行只5/18恢复，compact4/14、replay50 1/4。不同前缀/触发设置不能直接当作新树预测成功率，但反驳“库存策略天然是恢复专家”。

保留全部原始失败、核正前汇总及 retained T698。T743 是研究 pilot 的 normal 候选，不代表晋升替换 T698。

## 最小机制比较与推荐

| 机制 | 可回答的问题 | 主要缺口 | 判断 |
|---|---|---|---|
| 紧急停止/碰撞屏蔽 | 是否减少某些接触 | 不能证明脱困到达，可能将碰撞变成超时；停止可控性未知 | 不作主要推进机制 |
| 冻结 normal＋因果停滞门＋单一固定 recovery 候选，零学习 | 实际触发状态是否有技能互补，切换/交接是否有益 | 候选可能无恢复能力；增加容量；小面板局限 | **先准备并独立注册一次结构 pilot** |
| 立即新 recovery RL，同时改门/加 critic | 可能获得新脱困技能 | 混入触发、数据、训练、价值估计等变量，失败难定位 | 结构有价值后再独立提出 |

唯一推荐中间一项。第一版没有停车叶，只有 normal/recovery 两个动作分支。原生 GOAL、接触、边界、时限合同保持；停机或超时不记成功。紧急停止只有在实际接口表达能力与物理理由核实后才讨论，不保证不会碰撞，也不等于学会导航。

父流程已经收敛的文字 pilot：18既定完整原始起点（train12/dev6）＋18exact；T743原始基线14/18＝9train＋5dev、0collision。混合系统候选门为≥15/18、原14个成功零 lost、0collision，而且新增成功必须真实触发 recovery。拟 science physics1,628,828；commands、墙钟与原始数据容量尚待预检和独立新授权。本报告不注册、不launch，也不借用 T746 已结束预算。exact 只验证重现，不能增加独立样本；该18例已曝光，不是 fresh test，更不能代表旧403/source7保持。

准备时固定合同，不做方法/seed/门阈值搜索：

1. 因果触发只用部署可得历史观测、相对最终目标与时间；不用 TaskID、左右标签、seed、地图、未来轨迹、事后成败。低速不等于停滞；必要绕行可能短期远离目标，因此一个预声明进展定义本身也需接受反证。
2. 固定一个 recovery 候选及迟滞、驻留、退出、最长恢复时限。错误触发与过早/过晚退出均会伤旧任务；不因失败换教师或延预算。两 actor 从 reset 沿实际完整 history 各自 owncarry，切换不偷清记忆，原 horizon 不重置。
3. 父流程先核对当前部署观测、动作映射、hold、动力学与动作域；这里不指定倒车、旋转或刹车。记录分支、实际动作、恢复退出、交接后结局、gain/loss 与真实总成本，区分无触发、触发未恢复和恢复后 normal 再失败。
4. 容量统计两个完整载荷、全部读出/中心/投影、树逻辑和状态。冻结 normal 只防参数被梯度覆盖，hybrid 误入 recovery 仍会丢旧成功。整个 hybrid 的闭环验收才支持行为保持。
5. 未过门停止该单候选，不自动扫阈值、换模块、追加 RL；触发而未成功不能被包装为“只差更多训练”的既定结论。

## 创新性边界

双策略恢复已有 Recovery RL，BT＋学习恢复技能已有 BTMG；冻结旧模块是保留旧参数的直接工程办法。三者组合不足以宣称原创算法，本轮也不是穷尽 prior art 的首次性检索。首个 pilot 的合理目标是机制可判读的工程证据。

若要主张新研究贡献，需要落到具体机制：同一非 TaskID 的可部署触发/交接合同，配合真正由 RL 获得的 recovery，在相同预算与明确总容量下，从 normal 实际产生的失败前缀恢复；把安全到达增益与碰撞变超时分开；检验完整 hybrid 的旧能力、未用于触发/技能选择的起点与布局，并对照 normal 与已知恢复结构。单策略抗遗忘还要求回到单一部署策略后证明保持，两个冻结模块本身不能回答。

本次仅原始文献/代码文本阅读、Stage Markdown 阅读并新建本文件；无模型/数组加载、实验导入、simulation、forward、梯度、拟合、science 注册、launch 或 Git commit。未更改任何现有文件。
