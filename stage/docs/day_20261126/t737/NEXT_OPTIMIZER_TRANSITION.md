# 下一协议草案：只检验BC→RL的Actor Adam状态交接

状态：**DRAFT_NOT_REGISTERED_NOT_LAUNCHED**。需要完整实现/预检/预算和新的明确学习时段；19:00学习截止保持，不因本草案延长。当前无新梯度或训练。

## 事前问题和唯一变量

BC已在原12起点真实确定性安全8项，第一次4个Actor更新后降为0；同批PPO代理和示范损失同时上升。源码中256步监督与后续RL共用同一个Adam。比较“继承BC Adam状态”与“只将Actor Adam状态重置”，定位优化器阶段转换是否足以解释这次退化。

原控制不重跑：T735 bc_state.pt.gz和model0.pt.gz为原起止，T736原8/12→0/12及exact/audit为已执行行为控制。原训练独立audit缺测仍缺测；只读原控制不能宣称其更新轨迹已独立认证。

新候选从**完全相同BC actor/value参数**开始；相同actor_lr3e-4、Value_lr1e-3、gradclip.5、PPOclip.2、sigma.2、gamma_native、MC优势/冻结Value、4epoch、demo=.1、完整GRU BPTT、原12示范。只新建Actor Adam（相同param顺序和超参、moment空、step0），Value optimizer照原BC状态；不额外做BC，不改seed，不加入旧保持或接受回退。

## 数据与计费

固定T735第一批24条underBC完整随机rollout；它们在BC处是on-policy已采数据，直接复用SHA和完整原件。它们已经用于原分支，故新分支与控制有共享数据，不能称独立训练重复或新泛化。复用数据不等于重跑原优化器：新候选仅4次新Actor+4次新Value，每role明确新账，原控制0额外update。不得装成过期T735剩余训练或独立审计恢复。

真实新内核预检拟每role1Actor/1Value的discarded更新，正式每role4/4；若实际需要额外预检须事前修订而非暗增。live/shadow/independent各单独记录BEFORE/AFTER、完整optimizer/state/hash、固定参数/当前carry与梯度。实际更新均须在授权学习截止前完成。

最终只测固定第4步模型，相同12起点12fresh+12exact，BC和原控制的T736结果复用不重物理。行为审计不自动修复原控制的训练audit。无旧403/完整174门、无模型自动晋升。

## 判读

主要报告同一24history上的起点/每次新step后PPO损失、示范损失、混合样本KL/clip fraction、raw latent KL及权重位移；它们是诊断输出，不能据此选某个中间step部署。固定最终模型的12逐IDsafe/collision/timeout/boundary、pairedBC丢失才是行为结果。

如果重置Adam后经验目标明显更稳且BC原成功保留改善，支持“状态交接是本次退化的一个贡献因素”；只有改变optimizerstate这一变量，不归因为新reward或保留方法。若经验目标好转但闭环仍0，说明还缺代理—部署对应；若两者都坏，则该解释缺少支持。单次共享数据结果不证明一般性，无显著性或顶刊承诺。

不通过后不自动开不同lr、BC步数、demo权重、seed队列。完整确定更新核、metadata预检及费用后才准备可运行protocol。预算应由T735实测而非只用初始化短样本估算；本草案尚未给出合格的wall/storage硬上界，因此不能注册。
