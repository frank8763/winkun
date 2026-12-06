# 扰动回放与闭环技能保留

2026-12-06 · Stage 一手文献核对与未执行的消融草案

T821 两个等幅回放臂在同一次真实遗忘中都救回了丢失的旧任务，并保住了另一项旧任务。两臂新目标都缺完整终局。T823 中，原 U 在名义重置安全到达，而固定航向加 0.5° 后在 34,697 步超时，终距 2.1961 m。归档目前缺同一 U 的第二个独立确定性新成功重置。T826 的八项纯合成检查只验证数值保护，闭环保新与保旧的联合结果仍未知。这里最值得分辨的是，训练当前策略可能访问的扰动状态有没有收益，以及在同样的扰动行上专门约束两侧命令的相对变化有没有额外收益。 [T821](../t821_replay_history_closed_loop/FINDINGS.md) · [T823](../t823_fixed_new_reset/FINDINGS.md) · [T824](../t824_training_new_command_constraint/FINDINGS.md) · [T826](../t826_projection_guard/FINDINGS.md)

## 论文及作者实现

| 一手来源 | 核验结果与 Stage 边界 |
|---|---|
| Ross、Gordon、Bagnell，DAgger，AISTATS 2011，§3–4。 [正文](https://proceedings.mlr.press/v15/ross11a/ross11a.pdf) · [DART 作者的 DAgger 对照实现](https://github.com/BerkeleyAutomation/DART/blob/c6b2a860f393d274da20c0df8be06154b99070f8/experiments/test_dagger.py#L58-L83) | 逐轮从当前学生及按概率混合的专家闭环取状态，以专家在这些状态给出的动作标注并聚合。无遗憾结论针对所诱导的状态分布和代理损失，任务成本界还依赖单次偏离增加的后续成本。链接的源码是 DART 作者实现的对照臂，其先采混合轨迹，再对访问状态批量查询专家。Stage 可借鉴当前访问状态取样，必须另外证实内部标签 Actor 在偏移处确实能安全续行。 |
| Laskey 等，DART，CoRL 2017，§4 算法 1、附录 B/C。 [正文](https://proceedings.mlr.press/v78/laskey17a/laskey17a.pdf) · [数据收集](https://github.com/BerkeleyAutomation/DART/blob/c6b2a860f393d274da20c0df8be06154b99070f8/experiments/tools/statistics.py#L104-L135) · [协方差估计](https://github.com/BerkeleyAutomation/DART/blob/c6b2a860f393d274da20c0df8be06154b99070f8/experiments/tools/noise.py#L35-L51) | 专家示范过程中向动作注入噪声，迭代用学生与专家的动作差拟合噪声协方差。代码将真正施加到环境的动作与未加扰的专家标签分开。附录的随机协方差实验显示，预先选好噪声尺度时，随机方向的协方差也可达到相似效果。一次起始航向扰动只提供单方向初始条件覆盖，DART 的动作噪声则持续改变沿途访问状态。 |
| Pfrommer 等，TaSIL，NeurIPS 2022，§3 命题 3.1、定理 3.1、§5 图 2。 [正文](https://papers.neurips.cc/paper_files/paper/2022/file/7f10c3d66c3b7863a9cda255dcac5bb7-Paper-Conference.pdf) · [作者一阶与二阶实现](https://github.com/unstable-zeros/TaSIL/blob/4b10cb71a220dac0cf961618b8d68580c4779722/imitation_learning/__init__.py#L43-L79) · [二阶损失](https://github.com/unstable-zeros/TaSIL/blob/4b10cb71a220dac0cf961618b8d68580c4779722/imitation_learning/__init__.py#L116-L123) | 作者已把动作与导数匹配分别加到 BC、DART 和 DAgger，并在 MuJoCo 比较。代码直接算专家与学生的 Jacobian 和 Hessian。局部保证要求专家闭环在指定输入幅度内满足增量输入到状态稳定，且策略满足相应光滑性及近似条件。Stage 的接触终止、命令饱和、观测分段与历史变化需要分别核验。沿重置家族测得的动作差只描述该家族上的有限变化。 |
| Ke 等，CCIL，ICLR 2024，§4，及作者的扩展预印本。 [原正文](https://arxiv.org/pdf/2310.12972) · [扩展正文](https://personalrobotics.github.io/CCIL/static/pdf/ke2025ccil.pdf) · [作者生成器](https://github.com/personalrobotics/CCIL/blob/12b2fbf8c336ed55a35e942f471d7c96a0f69005/src/ccil/core/generators.py#L39-L106) | CCIL 在示范邻域拟合局部连续动力学，据此生成把状态拉回示范附近的纠正标签。作者当前代码含后向一步和数值求逆，两种生成路径对候选状态分别用近似公式或求解并检查残差。扩展文讨论按模型误差筛标签。Stage 可采用完整状态恢复后原生闭环成功作为标签资格，以实际接触与终局核验一条已观察的续行。资格只覆盖相应轨迹。 |
| Zhang 等，*Action Chunking and Exploratory Data Collection Yield Exponential Improvements in Behavior Cloning for Continuous Control*，ICLR 2026，§3–5、§7、图 1。 [正文 v5](https://arxiv.org/pdf/2507.09061v5) · [会议版](https://openreview.net/pdf/1965aa11a5e0bb7a628db3b91365c5110a86a5be.pdf) · [作者图表](https://simchowitzlabpublic.github.io/action-chunking-project/) | 开环稳定时，满足结构条件的动作分块可以减缓误差复合。扰动示范在另一种稳定性与激励条件下有界。作者的 Humanoid-v5 对照中，简单噪声能提供局部探索，迭代 DAgger/DART 可因劣质滚动或激进的协方差整形落后。Stage 可据此优先检验一个固定训练扰动与其数据覆盖。现有记录无法确立全程的增量稳定性、全状态可控激励或开环稳定性。 |

**反证。** Simchowitz、Pfrommer、Jadbabaie 在 COLT 2025 构造了连续控制情形，即使动力学稳定、示范动作回归误差小，也可能因示范分布太集中而让受限策略族的闭环误差随时域指数放大。该结论有明确的策略类限制及覆盖例外。Stage 的小动作误差和 T823 超时与这种风险相符，两者不足以识别同一增长机制。Czarnecki 等在 Sobolev Training 已明确讨论通过有限差分近似导数。TaSIL 又已组合了导数损失与扰动采样，所以本草案的研究贡献只能来自在持续更新中隔离并检验「同一批原生可恢复历史上的两侧控制响应」是否有增量。 [反证正文](https://raw.githubusercontent.com/mlresearch/v291/main/assets/simchowitz25a/simchowitz25a.pdf) · [Sobolev Training 正文](https://proceedings.neurips.cc/paper_files/paper/2017/file/758a06618c69880a6cee5314ee42d52f-Paper.pdf) · [TaSIL 图 2](https://papers.neurips.cc/paper_files/paper/2022/file/7f10c3d66c3b7863a9cda255dcac5bb7-Paper-Conference.pdf)

## 同时检验数据覆盖的扩展消融

[首轮方案](PLAN.md)只比较未纠正 U、同数据逐点回放和纠偏响应加权。下文的四臂设计可以进一步分辨扰动数据本身的效应，属于另一个有界问题。

**原生数据资格。** 在采集前按完整重置家族冻结训练清单和独立开发验收清单。训练抽样只依据训练合同中的车辆起始容差确定单个对称航向幅度 ±h，并用原生重置重生完整物理状态与实际可观测历史。既有 T823 的结果不用于选 h、定位置或挑训练家族。各分支先由块末 U 自主运行到预锁的早期训练时点，取得当前访问状态。训练专用旧任务使用一个先前成功的内部冻结 Actor，新任务使用一个训练来源合格的内部冻结 Actor。按分支自身已发生的可见观测和实际命令历史，因果重建标签 Actor 的内部状态，然后由它从此处确定性续行。只有整条原生轨迹最终安全到达时，接管后的实际执行命令才有资格作为监督标签。标签窗口从接管后开始。失败和删失按事先固定的采集清单原样计数。场景标识、策略可见历史之外的模拟器状态、航向干预元数据和终局仅用于数据生成及资格核验。部署 Actor 读取训练合同已有的可见输入。 [DAgger 正文](https://proceedings.mlr.press/v15/ross11a/ross11a.pdf) · [DART 收集源码](https://github.com/BerkeleyAutomation/DART/blob/c6b2a860f393d274da20c0df8be06154b99070f8/experiments/tools/statistics.py#L104-L135) · [CCIL 扩展正文](https://personalrobotics.github.io/CCIL/static/pdf/ke2025ccil.pdf)

**共享数据的最小例。** 一次候选协议可固定旧、新各两个完整训练家族，各做中心及 ±h 三个确定性闭环，共 12 条采集上限。预锁同一前缀窗口与每家族八个 ±h 对齐时点。两侧都通过终局、同阶段且满足预定邻域及未饱和判据时，才给该家族的 16 个命令标签。时点用原生决策时间对齐，各自用本分支重算策略历史。中心臂在同窗口中预锁 16 个不同决策时点。合格家族齐备时每个适应臂总计 64 条辅助命令，以完整重置家族作为分析单位，单条原生轨迹内的多个决策行是相关观测。这里的家族数、时点数和总上限是设计示例，登记前须按真实数据、物理调用、墙钟和容量核定。若缺任一预定家族、动作在量化后全无分辨率或前缀未形成合格配对，止于数据资格结果。 [TaSIL 局部假设](https://papers.neurips.cc/paper_files/paper/2022/file/7f10c3d66c3b7863a9cda255dcac5bb7-Paper-Conference.pdf) · [CCIL 生成与筛选](https://personalrobotics.github.io/CCIL/static/pdf/ke2025ccil.pdf)

| 臂 | 辅助监督 | 对照用途 |
|---|---|---|
| U | 共同的纯 PPO 块末 Actor | 给出继续学习时旧遗忘和新到达的参照。 |
| 中心 BC | 每家族中心历史的 16 条真实命令，逐点回归 | 与扰动 BC 比较同标签量下的训练覆盖。中心臂的时间点及样本相关性须如实报告。 |
| 扰动 BC | 每家族同一组 8 对 ±h 历史，共 16 条真实命令，逐点回归 | 给出扰动采样本身的效应。 |
| 扰动 BC 加命令差匹配 | 与扰动 BC 一字节相同的行、标签、配对顺序与逐点项，每对再匹配两侧命令差 | 检验同数据下的配对损失增量。 |

若每侧的候选与标签命令误差为 \(e_+\) 和 \(e_-\)，测试项为 \(\lambda\lVert e_+-e_-\rVert^2\)，\(\lambda\) 预先固定。这个项增加对两侧差分误差的惩罚，标签仍是同两条命令。在行动映射含离散量化时，以共同可微的有界命令代理求梯度，另外核对真正施加给模拟器的转向与驱动命令在两个分支的差分。若差分在命令分辨率内消失，只记录代理变化。先精确复用或重建同一起始 Actor、Adam、冻结优势及真实 PPO 批产生的块末 U。三个纠正臂从共同 U 末各有一次等 L2 范数的参数纠正机会，使用同一训练侧 PPO 下限、同一参数掩码和同一已验证的有限步规则。纠正只改变研究副本的 Actor 参数，三个臂均沿用块末 Adam 矩。离线核验记录实际位移、KL、PPO 代理与接受计数。任一臂无法实现预定剂量或通过有限步合同，则配对主比较缺资格并保留具体原因。纠正标签作为独立辅助监督，真实 PPO 批保留其行为密度来源。部署只运行完成后的单一 Actor。 [TaSIL 作者损失](https://github.com/unstable-zeros/TaSIL/blob/4b10cb71a220dac0cf961618b8d68580c4779722/imitation_learning/__init__.py#L62-L79) · [T820 匹配资格](../t820_replay_history/FINDINGS.md) · [T826 数值检查范围](../t826_projection_guard/FINDINGS.md)

**终点判定。** 候选生成前锁定共同的旧任务保留面板和一组独立新重置，由同一未纠正 U 给出基线。对已经锁定的新项，分别报告 U 成功且候选仍成功，以及全固定清单上所有臂的 GOAL、CONTACT、超时和删失。前者回答保新，后者显示总体习得与失败。若独立新重置上 U 无成功，保新效应缺资格，后续成功只回答习得，不能视作保留原来已有的新技能。联合正证据要求同一检查点保护目标旧项、保住合格新项，并相对匹配对照显示增量。若两个扰动臂相同且都优于中心 BC，结果局部支持训练覆盖，命令差匹配的增量未见。若只有差匹配臂优于扰动 BC，结果才支持配对损失的局部增量。若只有训练差分误差下降，闭环效果仍未成立。每个验收均使用约定的原生终止和同一锁定起态的自主执行。旧历史重生、已知名义到达与单一近邻变体只作固定诊断。 [T821](../t821_replay_history_closed_loop/FINDINGS.md) · [T823](../t823_fixed_new_reset/FINDINGS.md) · [对照理论与限制](https://arxiv.org/pdf/2507.09061v5)

本次交付为文献与协议草案。核对范围为公开论文、上列作者代码和 Stage 既有文字证据。新增注册、训练、模拟器步进及保存模型均为 0。
