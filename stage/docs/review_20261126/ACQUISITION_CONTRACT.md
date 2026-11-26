# 下一项获取参考：数据与可塑性合同

状态：**PREPARATION_ONLY / NOT_REGISTERED / NOT_LAUNCHED**。2026-11-26。只准备路线图第1关的一个候选，不是已完成的可执行学习协议；没有新梯度授权、Actor更新或仿真。

## 已核实的物理资产

B0：`stage/runs/t717_onpolicy_recovery/initial_sigma.pt.gz`，SHA256 `a1aade3ed7ea5530073fa324cecf84436ae821d26512d32d18e1a659e328c852`。完整actor state张量为**2,783,560B**，包括所有几何中心/半径与归一化，不用压缩文件大小替代部署字节。

仅权重结构检查支持以下拟定可塑性；并未执行梯度连通检查：

| 可训练部分 | 参数数 |
|---|---:|
| encoder | 15,488 |
| GRU core | 37,248 |
| 原head | 130 |
| drive adapter | 5,953 |
| steer adapter | 5,953 |
| 固定数量compat中心的输出系数 | 2,810 |
| replay MLP head | 20,198 |
| **合计** | **87,780** |

固定buffer仅`mean`、`scale`、`compat_centers`、`compat_radii`。不扩中心、不改半径、不增head或外部状态；已有径向基读出属于B0部署架构，不能称一个从零纯MLP。解冻这些神经参数可能破坏旧能力，必须完整测量，不能预称修复。

原12训练ID和来源固定于`stage/docs/day_20261126/NEXT_AFTER_T734_SOURCE_INVENTORY.json`：compact9、replay50三条。12原件SHA均匹配，基本`states[N,120]`、`actions[N,2]`、`rewards[N]`、正`native_counts[N]`、末端GOAL且无提前终态均通过。它们是两份既有policy的训练用成功库存，不是单policy12/12。

实物报告：[TENSOR_AND_SCHEMA.json](../../runs/acquisition_preparation_20261126/TENSOR_AND_SCHEMA.json)。14项输入SHA在报告中，检查前后未变。仅此结构核查不证明奖励公式、float32动作分派、真实安全边界、initial状态、fullprefix或carry的完整合同通过。

## 源码审查得到的实现边界

现有`speed_actor.Actor.sequence`由零carry处理完整时间序列，并动态调用继承后的`location`；其encoder/GRU存在可求导路径。原T717等学习器却在`no_grad`下缓存特征，再只训练replay head。**不能只打开requires_grad后复用旧缓存**。

下一内核必须从真实reset、当前学生自己的完整观测历史重建carry。以完整历史BPTT为拟定方向；若实际成本迫使采用截断，须事前另写梯度范围并披露近似，不能把detach的burn-in称完整历史梯度。需要逐步step与sequence前向等价、时间/batch轴以及reset边界红绿检查，之后才准许有计数的梯度预检。

来源教师的hidden仅作旧原件审计，不可注入学生。不能把名义示范的状态当学生实际占用，不能给偏离状态未经恢复验证的教师输出贴专家标签。

## 尚待完成，未通过不能启动

1. **数据合同**：逐源检查完整初态/场景/目标/原horizon、观测因果链、实际clipped-float32动作、raw/密度语义、奖励/native clock与终态安全标准。开发6的动作/轨迹不得进入训练。没有重跑教师或修改来源的授权。
2. **固定学习定义**：监督目标采用执行动作的内部误差/边界可行集语义，不为确定性示范伪造Gaussian logp；学生RL目标、示范衰减、优化器与确切轮数尚待一次锁定。不静默把原折扣奖励改成safe indicator，不扫权重/seed救结果。
3. **真实梯度与独立重建**：逐张量梯度连通、规定BPTT、owncarry、密度/终态、live-shadow-independent、完整optimizer resume，预检更新与正式更新独立新账；现没有运行任何一次。
4. **固定验收**：最终预定checkpoint，训练12/开发6/完整旧403/新174/另24，完整ID及碰撞/超时/边界，paired旧392丢失与重新获得分开。采样训练成功不替代确定性验收；不按开发结果挑模型。
5. **最坏预算与资源**：计算全序列内存、checkpoint/optimizer/live-shadow-independent/原件/验收raw峰值和全过程deadline，扩全部历史root/unit/source/PID强守卫。当前仅约778MB存储准入余量；不能把权重仅2.8MB误当整个实验只需2.8MB。现有科学预算与截止不延长，完整预算不准入就只留方案。

## 本次核查账

`ACQUISITION_CONTRACT_METADATA_20261126`仅一次登记60秒science上界，实际0.84秒；0forward/0梯度/0optimizer/0native。检查脚本不导入policy或模拟器模块。只读旧原件，结果写独立新目录。此账不增加旧Actor4096或transportcap，未发生远端请求。

下一交付应是以上缺项均具体落地的单一可审查协议；在它完成前不能称新实验“接上了”。本合同与[论文主张合同](PAPER_CLAIM_CONTRACT.md)分开：工程获取通过不自动成为算法创新。
