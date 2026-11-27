# T748：场地违规之前的统一目标接近接管对照

状态：用户要求下一轮，独立准备中，未注册/未launch。唯一候选，0新学习/RL/optimizer。T747原结果14/18、4次失败及局部门False均保留，不改写或续跑旧root。T698保留。

新增证据修正上一轮解释：保存完整轨迹显示四个T747触发任务的首场地越界均早于首树接管，分别3.2/3.4/11.2/11.8秒。目标均在(≈0,6.8)，离场地边界仅0.2m；4项已经发生的全程安全违规，不能靠后来恢复重新变成safeGOAL。此前“触发存在而恢复无效”不是完整的归因。TIMING_DIAGNOSIS.json给出逐ID SHA和时刻，未加载模型/新前向/native/梯度。

因此先拒绝越界后恢复RL训练，改为一次接管谓词对照。normal同T743/recovery同T712replay50、动作域、原horizon、5cm/4s停滞门、1–5s驻留、10cm退出、2s冷却/最多2次全部不变；仅在原进入谓词加入原部署观测goal-distance≤2m的OR条件（仍需距目标>0.3m）。这是统一的工程接近目标区，非每ID挑时刻/最早可行点，也非预测风险/动力学搜索；2m不被宣称最优或安全保证。观察到1m接管在其中两项仍晚于旧越界，说明仅凭“更早一点”不能默认资格；最终只注册本2m规则，无门阈值网格或失败后救参数。

首次只完整测试原4个失败起点，均已曝光：train3/dev1标签仅作分组，无任何拟合；正常14项未测，不能声称保旧或完整18门通过。固定列表全部4fresh＋4exact，原T747和T743真实完整参照按SHA复用，不重复旧物理。单新系统完整prefix必须与原正常执行前缀精确相同，第一次接管须仍在原场地内；所有完整物理、两owncarry、树trace、raw/proposal/实际命令、clock/reward/native integrals与场景/初态/goal/hash独立审计。原GOAL/碰撞/timeout/边界规则不变。实际worker零native取消同时读取当前真实native GOAL与动作接口源码作合同，不用过时基础类猜语义。

有限诊断正门：4项和exact/audit全部完整，至少1项真实全程safeGOAL、0collision，新增成功确实进入恢复，首次接管前未越界。所有4逐项报告，余14/旧403/174/布局72明确NOT_EVALUATED。若4项均无增益，停止该固定谓词/策略组合，不追加门阈值、驻留、teacher、seed或RL队列；也不据此否定所有早接管或恢复学习方法。若有有限正例，后续原14/完整旧新面板必须另行准入，不能重复消费本4项或拼策略计数。

独立max512896physics/32cmd（8science+14正式管理+3预检=预计25）、science1000秒/audit300秒、prepare300一次预留/main450/audit150/close60/final90，完整最坏1050秒=17分30秒；注册后native25min/all35min，今日20:15/21从严。不借T747已用53命令，不修改旧Actor/campaign cap。无学习不申请新梯度或17点后时段。

own32MiB/child24MiB，full8raw结构上界约16MiB加12MiB元数据必须足额；原9.75GiB准入+128MiB余量/10GiB硬限/free40GiB保持，原件0删除。Stage CPU8..15/800%/Nice19/RAM8GiB/noSwap，7workers8..14、部署1thread/CPUonly；Phase只资源metadata，冲突只停本组不延deadline。全历史strongguard扩T747及所有准备unit，真实预检/源码精确本地Git树/唯一launch/one-shot离线收尾，remoteDEFERRED/0networktransport，无自动下一科学。

研究性质：一次因果交接时机的已曝光条件试验，无新RL/原创算法/固定容量抗遗忘/未知地图主张。原T7165/18教师反证、T746负结果、T747科学结果及全部原始失败raw保留。PRIMARY_REVIEW.md中原恢复梯度方案仅是未实现条件公式，本轮不训练它。
