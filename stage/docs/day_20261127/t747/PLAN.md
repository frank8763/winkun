# T747 双神经分支的因果停滞树资格验证

用户2026-11-27“好，那就开始吧”接受已提出的18fresh+18exact零学习结构验证。只此单候选，normal固定T743，recovery固定T712replay50；无地图/路点/TaskID/人工动作、无新学习或新强化学习结果。允许运行时树切换是用户本轮对旧限制的明确调整。全部旧模型/失败/raw保持，T698保留。

树仅使用原120维部署观测：x48为裁剪目标距离/10，x119为上一真实native hold count/100；计时按0.002秒/native。持续2000native ticks(4s)无至少0.05m的新进展且距目标>0.3m时进入恢复；恢复至少500ticks(1s)，进展0.10m后退出，最长2500ticks(5s)；退出冷却1000ticks(2s)，每回合最多2次。无阈值/teacher/seed搜索。临时绕障也可能触发，完整得失将直接检验该规则。不是未来风险/动力学预测树。

两actor从reset沿实际完整观测流各自更新owncarry，不借hidden、不在交接重置记忆或horizon。选中神经命令原clip→float32执行；未选提案只作审计，不能冒称onpolicy执行。完整保存双carry、两动作提案与raw/loc、树mode/reason/state与native clock、实际动作、原120obs/full物理数组/奖励/初态native/scene/goal及exact，并独立复算。无停车叶，无倒车/制动域变更。原始到达/碰撞/timeout/适用边界规则不放宽。

固定原train12/dev6全部18已曝光起点，基线T743原完整audit14/18=9/12+5/6、0碰撞按SHA复用。只运行新混合18fresh+18exact，全prefix物理和剩余原horizon均计入；最多1,628,828physics/64cmd（36science+14正式管理+3预检管理预计53）。完整局部资格：>=15/18，原14零lost，0collision，至少一个gain真实使用恢复分支。任一missing明确未完成。任何fail停止本固定包，不调时点/策略救。18例不能证明旧403保持、独立地图、统计优势或固定容量抗遗忘。

准备600science秒保守一次计（包含此前约1.2秒合同导入检查），main900s/audit300s/close60/final120，完整最坏1980s=33min；独立science1800/audit600。预检0physics/0optimizer，但双actor真实前向与完整cached18 identity fixture审计会实际执行并计调用数。root注册后35min停native/45min全停，且今日20:15/21全局从严。不得借T746已消费预算或延其deadline。

本组采用更严格9.75GiB磁盘准入、10GiB硬限/128MiB余量/free40GiB不变；own72MiB/child64MiB，所有raw按3072B/decision+8192固定头+压缩上界+65536ZIP头核算，加16MiB元数据必须足额。若schema实际超界或最新余量不够，不通过准入，不删旧证据。保守统计双模型完整tensor容量（不假定共享/压缩）；独立新系统不沿用2779660B固定容量主张。

Stage CPU8..15/800%/Nice19/RAM8GiB/noSwap/CPUonly，7nativeworker8..14，部署单线程；Phase仅资源metadata，冲突只暂停本注册组，deadline不延。真实helper/worker零native取消、identity完整载荷和双carry/树/reward损坏拒绝、全oldguard覆盖T746真退及历史PID证明后，锁定全部source/input/protocol，本地精确Git树唯一launch；one-shot offline finalizer真退后分析，remoteDEFERRED/0networktransport，无自动接力。

文献、动机与创新边界见../rl_tree_navigation/PRIMARY_REVIEW.md和DESIGN.md：Recovery RL已有task/recovery双policy，BTMG已有BT+学习恢复。本次仅检验结构包是否值得继续，T7165/18反证不改；通过后才另提真实树诱导状态上的恢复RL，当前不注册该学习。冻结normal只保护其参数，完整混合行为仍可能遗忘。
