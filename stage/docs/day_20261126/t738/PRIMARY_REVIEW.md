# T738：BC→RL Actor Adam状态交接的一手核查

2026-11-26。只读文献/文本核查；本文件不构成注册、学习时段延长或启动。检索与写作限5分钟；未导入训练模块、读取模型/轨迹数组、计算梯度、调用优化器或步进native。Stage only。

## 结论和本项目证据

**适合做一个有界、可被否定的状态交接诊断；目前不能认定Adam状态是根因，也不能承诺reset会修复退化。** [T737 FINDINGS](../t737/FINDINGS.md)已报告固定24条underBC历史上，BC→原model0的四次Actor更新后，PPO代理和12条示范动作损失同时变差；[T736配对结果](../t736/PAIRED_RESULTS.json)在同12个原训练起点确定性安全到达为BC 8/12、firstRL 0/12。原控制训练独立audit缺测保持缺测，本次不补原训练重建。

唯一候选干预应是：从**同一个BC边界Actor和Value参数**开始，仅用相同超参、相同参数顺序的新Actor Adam替换继承状态；排除原Actor BC的256步moment/step，Value及其optimizer照原边界状态保留。不能从B0重新初始化Actor、额外做BC、改lr或改目标。这与[T737下一协议](../t737/NEXT_OPTIMIZER_TRANSITION.md)一致；这里是文献支持的协议建议，尚无T738训练结果。

## Adam状态为什么是实际变量

Kingma与Ba的Adam论文v9（2017-01-30），Algorithm 1和§2–3，将更新写成：

\[
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\quad
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2,
\]
\[
\hat m_t=m_t/(1-\beta_1^t),\quad
\hat v_t=v_t/(1-\beta_2^t),\quad
\theta_t=\theta_{t-1}-\alpha\hat m_t/(\sqrt{\hat v_t}+\epsilon).
\]

因此有限维优化状态包含权重之外的moment和计数。BC结束时保留这些量，会把BC梯度历史带入RL更新；同时清零moment/step会一起改变历史方向、逐坐标缩放与偏差修正时钟。**这是由公式推出的机制可能性，不是已经观测到的错误方向。** 论文也明确面向非平稳目标；目标切换本身不意味着必须reset。[Adam原论文，Algorithm 1、§2–3](https://arxiv.org/pdf/1412.6980)

PyTorch官方固定版本v2.5.1的`Adam._init_group`（约118–155行）只为有梯度且空状态的参数延迟建立零`step`、`exp_avg`和`exp_avg_sq`；`_single_tensor_adam`（约340–405行）先递增step，再更新moment并使用step计算bias correction。因此新Actor Adam的“起始step0”可以表现为空state，首次实际更新后才出现step1；不能把“没有预分配零tensor”误判为未reset。应核对完整param groups和实际执行后状态，`zero_grad()`不等于清除这些moment。[PyTorch官方Adam源码v2.5.1](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/optim/adam.py#L118-L155)、[更新实现](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/optim/adam.py#L340-L405)

这里检查的是固定公开版本的语义，**没有导入本机Torch，也没有认证本机版本/后端与该tag逐字相同**。实际协议仍须锁定本机源、dtype/device、foreach/fused等原配置。reset组合了三个状态量，单次比较不能进一步归因于“动量”或“二阶预条件”中的某一个；也不保证四个有限lr更新逐步降loss或维持闭环能力，这是本诊断必须测量的结果。

## 既有实践和相反证据

Nikishin等《The Primacy Bias in Deep Reinforcement Learning》（ICML 2022）已直接比较optimizer-only、parameter-only及standard resets：附录Figure 9在四个DMC任务、DrQ中报告保留权重时，仅reset optimizer statistics几乎没有改变训练；参数reset而保留optimizer的结果接近standard resets。这足以说明optimizer状态reset/消融已有先例，不能把本次做法称新算法。它也是重要反证：reset可能无效。[作者论文全文，附录Figure 9（PDF第13页）](https://arxiv.org/pdf/2205.07802)

该反证不能直接否定本项目：DrQ的视觉连续控制、重复reset及replay学习，与这里一次BC→完整history PPO目标切换、仅四个Actor步、固定原生动作/奖励/终止不同。反过来，该论文的参数reset收益也不能迁移为这里仅reset Adam必然有效。此次不引入该文的参数重初始化、replay方案或额外训练队列；未采用或复制作者实现。

## 锁定比较与可解释范围

1. 固定原BC采出的首24条完整rollout及原12示范，复用原始SHA。它们在BC处由该policy采出，但后续多个epoch共享旧history；不称新policy重新采样，也不称独立训练重复或新泛化数据。奖励、MC目标、冻结优势/Value规则、完整GRU历史、clip、sigma、四个epoch和demo权重都按原核保持。
2. 每个live/shadow/independent role正式各4 Actor+4 Value更新，另各1 Actor+1 Value丢弃预检；丢弃分支不能串入正式初态。所有实际更新含预检和独立重建均须在新的明确学习时段内。旧19:00学习截止已过，本文没有授权延长；目前只准备。
3. 控制直接复用原T735 model0/T736结果，**不重放原BC Adam或原RL四步**。新分支的完整state/hash及独立重建可认证新分支，不能反向补齐原控制缺失的训练audit；因此保留对原控制更新实现未独立认证的因果限制。
4. 事前固定最终第4步模型验收原12起点12fresh+12exact；逐ID记录safe/collision/timeout/boundary及BC成功丢失。同步报告起点与每步后代理、示范损失、KL/clip fraction和权重位移，不凭这些量挑中间checkpoint。exact复现增加可信度，不增加独立样本数。

若最终代理与原BC成功保留同时改善，可支持“该状态交接对本次退化有贡献”，不能宣布唯一根因、一般性抗遗忘或新旧整体能力过门。若代理改善但闭环仍0，保留代理—部署缺口；若都坏，当前reset解释未获得支持。失败后不自动扫lr、seed、demo权重或追加轮数。T698及原失败证据保持，不自动晋升。

查看范围：Adam Algorithm 1/§2–3；官方PyTorch固定tag初始化与更新源段；Primacy Bias附录Figure 9及相邻reset说明；本项目T737两份文档和当前研究状态。未声称读尽相关论文、执行作者代码或读全原始聊天历史。
