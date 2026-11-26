# T741：固定随机恢复与双支线数据对照

用户在T740结束后明确要求继续通宵、多支线、多CPU，目标RA-L。本协议仅一次有界接力，沿用已授权11月27日07:30停学习（含独立重演）、08:15停native、09:00全停，以及Stage物理CPU8..15、总800%、Nice19、RAM8GiB/noSwap、CPUonly。各job更早deadline仍从严。离线本地精确Git树启动，无外网/heartbeat依赖。

## 问题

T740完整12项教师恢复6safe，BC原失败4项恢复0/4，因此该原任务按门结束，原状态/原始数据不变。现在分别回答：这些固定失败状态是否有小幅随机神经续行的安全实现；在当前学生上增加名义监督与增加真实安全恢复后缀，分别改变多少完整闭环能力。它们是经验机制对照，不是新算法、完整DAgger/SIL复现或RA-L已达标。

## 固定三支线与数据

1. 在原BC失败4项、原T740同一首次1cm偏离点，沿用原compact/replay50分配和原教师sigma=[.05,.05]，各4个固定seed `[20261126741,replicate,training_ID_position]`。16fresh+16exact，真实BC动作prefix从reset重放；教师从该真实历史重建自己carry，原剩余horizon自主续行。全部结果保留并审计，不换点/教师/幅度/seed。每ID只取事前seed顺序中首条verified safe轨迹作标签；这是固定采集规则，采样成功不等于确定性学生学会。
2. 名义对照：从原BC8/12同SHA模型开始，原12名义成功轨迹每ID两个等权slot，fresh ActorAdam、lr3e-4/gradclip.5，96步全参数87780（含GRU37248）监督。
3. 恢复增强：同初值、96步、Adam和每ID两个slot。slot0仍名义轨迹；slot1优先采用失败4项新合格随机后缀，其余8项采用原T740已verified safe的6条后缀，未安全项用名义slot。完整prefix参与owncarry/BPTT，prefix动作不作标签。原T740全部SHA+audit直接复用，不重复native。若新4项仍全失败，仍完成预先登记的6条已有恢复数据对照，明确其不提供原失败4项的新纠正能力；不为填时间追加方法。

只有成功且exact/audit PASS的自主后缀可进入监督。任何工程missing/error不能冒充任务失败或静默nominal fallback；先停止相关science并保留实际账。无PPO、Value、RL、规划器、路点、runtime teacher/router/TaskID。

## CPU并行与隔离

真实准备先检查双进程CPU14/15及内存：名义与增强训练live+shadow各在一个核上同时运行，每个torch1thread，总Stage cgroup8GiB。两组正式science均退出后才顺序独立重演（CPU15）。原生支线与最终验收使用7worker CPU8..14。只有这两个固定训练child允许同时科学写同一注册root；所有外部runs/source/archive不并行。Stage只检查Phase进程CPU资源metadata，物理核重叠时仅让本组让步，绝不动Phase，deadline不暂停。

## 验收

固定最后第96步模型。两组均完整旧403、新174、另24原起点确定性验收，9个预固定exact（旧原exact列表前4、新前4、另24前1）；所有fresh完整payload/carry/initial/reward/nativeclock审计，exact不是独立样本。训练12/开发6从174提取。报告每组old/new safe、碰撞/超时/边界、B0旧392丢失、新得失以及B-A paired gains/losses；开发面板已曝光，非未知地图泛化。无中期效果停止或挑checkpoint，完整预定块顺序接完。最终实用标记仍沿用训练>=9/12、开发>=3/6、新>=102/174且碰撞<=41；联合标记另需B0原旧392最多丢4。门不是录用线，无自动晋升。

## 预算与停止

正式192 Actor每role、准备2每role、Value0；T740原1每role不改。新科学上界16260s/审计6120s，physics44,418,374/cmd1400。**T740实际+T741最坏仍<=原今晚science18600/audit7800/Actor258每role/physics45,739,314/cmd1560**，两份ledger分开，旧campaign/4096/transport cap不增。并行训练按各child实际科学耗时之和计费，不用重叠墙钟少记成本。

全程最坏约5小时32分（准备/本地source/收尾含在内）；两组正式main3000/4500、独立1500/2400，合并并行main4500。准备600上界一次计，恢复900+180、真实学习数据预检900、最终每组main1200+1200+600/audit480+360+180。登记前以真实step最慢值加30%验证96步live-shadow和independent都准入；不足不硬launch。

结构上界799,457,490B，own832MiB。当前global约9,443,393,687B，own最坏+128MiB余量低于9.75GiB准入，10GiB硬限/free40GiB不变，原件0删除。真实RAM/worker/helper/双训练CPU/完整resume/三角色精确、源码输入SHA锁定和本地Git树全部过后唯一launch。所有driver/helper/workers/审计/finalizer实际退出再给结论；本组结束即停，无新周期任务、外部网络依赖或任意方法队列。重大预算/工程失败仍停止，不能承诺任何错误下无限运行。

相关论文、作者实现及反证见PRIMARY_REVIEW.md。优先得到一份完整可解释对照，再依据结果规划论文，不用实验数量替代原创贡献。
