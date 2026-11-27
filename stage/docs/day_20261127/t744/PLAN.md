# T744 冻结候选的既有场景变化验收

状态：代码及零学习预检完成，未REGISTERED、未launch。2026-11-27用户要求“检查，然后继续”，已据此完成独立准备；新增native额度尚待本组明确确认。T743的原862条命令已全消费，本项不借用、修改或增加它的原账。

## 固定问题与对象

T743在相同底座、投影、1737中心和157684新增tensor字节下，完整旧403及source7保持，新174由77增至82、碰撞由53减至51；新增7、丢2。独立报告修正证明原finalizer误把fullfield边界适用到27个legacy8m任务，原错误报告/源代码/所有原件保留，权威结果为t743/VERIFIED_RESULTS_CORRECTION.json。有限正结果不构成未知地图或多seed结论。

本项只问：冻结这个已完成候选后，它在三个既定障碍布局的72个起点上，是否仍优于同源T703compact？不学习、不调半径、不改系数、模型/任务/seed/初态/horizon/成功规则。候选模型SHA为61ecc20141592c8a913d9ed559744c899f1574b927a3b0c3325c406873caa8ea，policy hash为d960fe76814feaa791884f1cb0073f965a0dd3ab4997add870c59c420076dd8a。旧403与source7只按同一checkpoint复用T743完整审计，不重跑。

## 任务与参照

完整沿用T713三布局各24项：seed202611240713/714/715，原11个世界固定圆柱按geomID顺序用default_rng(seed)在XY各uniform(-.4,.4)平移，目标、起态、车身/传感器/控制/奖励不变。所有72项和24个exact事前固定；原初态碰撞/端点净空资格和scene/native/goal/packet哈希全部复用，无新任务筛选或替换。端点资格不证明可行路径，失败不证明任务不可能。

T703compact、T694parent、B0三个同条件完整历史结果直接复用，不重复已消费native；旧结果分别28/72、27/72、30/72。T714的replay50 test_nominal属于不同scene hash，不能借ID重命名拼为本布局参照；本布局replay50明确MISSING，T743原174面板的完整强回放结果另保留。这是历史曝光三布局上对新候选的首次检验，不能称新增盲测、三个独立世界或未知地图泛化。

主比较候选对compact：逐ID新增/丢失/净差，安全成功、碰撞、超时和适用边界重叠，分别报告三个布局，不把邻近起点当独立训练重复。不筛选最好布局。正标记仅当净安全成功增加且碰撞不多于compact；未过即记录T743开发增益没有延续于这个扰动面板，不改同候选或继续seed队列。无自动模型晋升，T698保留。

## 执行与完整审计

唯一候选72 fresh+原固定24exact=96条science；全部full原始载荷保存。worker从reset开始，以自身carry运行，部署1thread；geometry只在reset时构造，传感器历史按新scene初始化且原始integration不变。独立审计全部载荷、动作clip→float32、owncarry、density、reward、native积分/数组SHA、exact数组相等，以及与复用compact逐ID初态/scene/goal完整配对。验收结束再核driver/helper/allworkers/unit/finalizer实际退出，不只依赖SEALED。

零学习预检PASS：完整72参照初态contract、真实新候选loader与worker cancel、helper cgroup、完整正载荷/损坏载荷拒绝。原场景hash解码预检失败（uint8[32]误用scalar.item）已完整保存于preparation_failed_001；只修正32字节hex解码、原绝对准备截止内接未消费块，0model forward/optimizer/native消费。原始失败不覆盖。

独立新增预算：science3000秒/audit600秒；最多5214528physics/113cmd（96science+14管理+3准备管理）；0Actor/Value/optimizer/RL。准备600、main1800、audit480、close60、final120，整轮最坏3060秒=51分钟。注册后native50分钟/all60分钟更早绝对截止，且不超过用户本组批准native/all时段。无学习窗口请求。

磁盘128MiB own，raw结构上界78120864B、含24MiB其它证据后103286688B；9.75GiB全局准入/128MiB余量/10GiB硬限/free40GiB，注册时重新核算。RAM8GiB/noSwap、Stage CPU8..15/800%/Nice19，7workers8..14、部署1thread；Phase只读取进程资源metadata、只暂停本注册Stage组，deadline照走。全部旧模型/raw/error0删除。

强守卫继承所有旧root/PID身份证明/driver/helper/unit/source，并增加T743真退及原汇总修正证据。科学活跃只读输入/progress/resources、禁止改锁定源码/protocol或外写其它runs，无并行science/audit/source/archive。只本地Git精确tree、remote/source/备份DEFERRED、0网络transport。本地one-shot finalizer完整汇总后退出，无周期heartbeat、无自动下一项。

待确认本组独立native额度和今日20:15 native/21:00 all上限后，最新准入通过才唯一注册启动；不推定T743授权自动扩展到本项。
