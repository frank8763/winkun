# T738完整结果及下一决策

2026-11-26。T738 science/driver/helper/workers/offline-finalizer均实际退出，训练独立重建与24行原生载荷audit PASS，15,038输入完整SHA经finalizer核验0失配；本次复核stat亦0变化。最终不是临时采样成绩。

| 固定同12原起点 | safe | 碰撞 | 超时 |
|---|---:|---:|---:|
| BC，T736既有行为审计 | 8 | 0 | 4 |
| 原继承BC Adam的4次更新，T736既有行为审计 | 0 | 0 | 12 |
| T738只reset Actor Adam的4次更新 | 7 | 2 | 3 |

新分支相对BC新增2项，丢3项，并非简单恢复了原来的7项：原8中保留5。新增两项为`T711_t502_field_sector0_offset2_r04_a112.5`、`...a292.5`；丢`T699_new_dev_task6_15_yawminus/yminus`及`T699_new_t502_field_sector0_offset2_yawminus`。前两项为碰撞，第三项超时且有边界记录。原件完整逐ID列表见[PAIRED_RESULTS.json](PAIRED_RESULTS.json)。全部成功集合都分别属于单一保存模型，不合并部署。

## 已支持的有限判断

在共享原24history、相同BC起点参数/数据/目标/4epoch/学习率/GRU/Value等条件下，改变Actor Adam状态使最终行为从原控制0/12变为7/12。这支持状态交接影响了这次退化；原控制独立训练audit仍MISSING，所以保留原训练实现未完整独立认证的限制。新分支独立audit不补原控制。

不能说总体能力进步：相对BC净少1项且多2碰撞，没有完成旧403、新174或开发6验收，无新旧整体门、跨地图或多seed结论。当前candidate不晋升，T698保持。对原“reset必修复”的解释只给部分支持。

## 更明确的下一故障模式

新reset分支首个Actor实际step后（不再是4步端点）：组合经验loss从4.57e-6增至0.093089，增强样本近似KL=.14812、latentGaussianKL=.15275、ratio越界67.46%。第4步虽有所恢复，组合loss=.041517、KL=.08804、ratio越界43.69%，仍比初始更差；示范loss约初值105倍。

因此不能只清除BC动量再用原标称步长裸更新。当前已经有单步实际证据：首个Adam提案跨出了较小策略变化范围，而且经验目标恶化。尚未得到该提案方向在足够小步下的下降性证据，也未证明Value/GRU/奖励是唯一根因。

下一唯一建议是一个**已有更新接受机制在当前循环策略上的匹配资格对照**：沿用reset分支所有条件，只增加接受前有限回溯，要求当前经验组合目标改善且到固定行为策略的有限样本latent KL受限；明确拒绝/异常时完整参数与Adam状态回退，固定最多4个提案和最后checkpoint。不能把少接受或全拒绝、回到BC8/12叫新能力。

该机制本项目T211/T216已经在线做过：旧七项保留而新LEFT未成功；T674/T678也反证局部代理/约束不保证闭环保持。本次只因T738提供了相同已学BC、同批数据和未受控步的匹配控制，才有继续做一项局部优化资格试验的价值。不能称从未尝试、新抗遗忘算法或整体解决路线。设计见[下一方案](../t739/PLAN.md)。

## 成本

正式每role4Actor/4Value加discarded preflight1/1，总5/5；新训练physics0，验收861,078physics/38cmd。正式science361.97s、audit137.19s，final分析另记；准备science300上界仅计一次。约19:11:56启动，19:20:27完成汇总。所有原raw/model/error保持，远端source/backup仍DEFERRED，无网络请求或transport charge。
