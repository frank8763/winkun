# T739完整结果复盘

2026-11-26。COMPLETE，training与24行行为audit PASS，driver/helper/workers/science/finalizer/unit均核实退出，15138输入stat0变化，finalizer已完整SHA核验0失配。模型SHA02a29edea1a809e3a01753302166ee974117cbfa7835a6765aafd969a84afbd6。

| 同12已曝光训练起点 | safe | collision | timeout |
|---|---:|---:|---:|
| 原BC | 8 | 0 | 4 |
| T738 reset裸Adam | 7 | 2 | 3 |
| T739接受前loss+逐ID KL | 3 | 1 | 8 |

T739相对BC新增0、丢5，不是净能力提升。第1—3提案各接受1/8，第4全部拒绝并完整回退；live/shadow/independent状态完全一致。经验组合目标4.571e-6→-.002922→-.003723→-.004639，接受时每个ID对固定BC和preproposal的latentKL均<=.01。第4即使1/64对BC的最大逐ID KL.010236>门而拒绝。门按设计工作；它没有保护同一policy的真实确定性闭环能力。

因此不能仅通过加严KL、继续回溯、增旧权重或把拒绝叫保留来接长PPO。结果是有限经验目标/条件分布门不充分的直接反例，不证明所有PG/KL算法无效或唯一根因是随机部署差异。T685/T686已有类似代理/真实样本偏离，不能假装本次首发现。

成本：physics1,005,490/38cmd，science698.87s、audit242.22s；各role正式4Actor4Value加预检1/1，合5/5。原T735独立训练audit仍MISSING，未补；T698/所有旧FAILED/raw/model不改。下一只准备一次匹配的纠正数据获取对照，非新算法、未证明遗忘解决。方案见overnight_20261126_27/t740/PLAN.md。
