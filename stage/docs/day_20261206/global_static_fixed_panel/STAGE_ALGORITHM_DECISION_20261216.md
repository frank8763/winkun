# Stage 投稿与算法判断　2026-12-16

**建议保留原分人法，按局部动作排序和失效分析准备三区试投，暂缓正式递交。** 新结果支持在同一种仿真设计中较强直接回归改善平均误差，后方变速和实际控制收益仍待验证。若目标为二区，下一项证据应来自新的验证设计。没有可据以估计录用概率的数据。

[四组并列与逐组剔除](PAPER_CF_RECOUNT.md) · [F 三臂、九种方法和所有错例](T1021_ALIGNMENT_RESULTS.md) · [短弧反解开发检验](T1022_CHORD_RESULTS.md) · [第 4.1 节已修订的英文作者稿与 F 附记](T1021_AURO_REVISED.md) · [术语更正和审稿意见](T1021_MANUSCRIPT_NOTE.md) · [原稿核签项目](auro_20261216/Author_signoff_CN.md) · [期刊与分区核对](auro_20261216/Journal_fit_CN.md)

## 可写进论文的结果

C–F 采用同一组冻结模型，四批 192 个新布局、768 个起点。原分人相对原八成员神经网络的平均绝对误差低 0.003217，事后分层重抽区间为 [−0.004966, −0.001358]。方向判对 733/757 与 712/757，相差 2.77 个百分点，区间 [1.18, 4.35]。分别去掉任意一批，两个总体指标的差值区间仍支持原分人。逐批看，只有 E 的 MAE 差区间不含零。后方同距变速反转双中差 2.38 个百分点，区间 [−5.44, 10.39]，去掉 E 后点估计转为 −5.00 个百分点。只报告平均值会掩盖这种不确定性。

两干预仅小安全 39 个，原控制也安全 13 个，三臂唯一小安全 26 个。原分人全部判对，强直接分别判对 36/39 和 23/26。每个起点有三条固定分支。这里的成功是判断哪一个已记录动作更合适，未让模型选择动作。真实 Actor 更新 0。有限且相关的安全子集不能支撑零风险、闭环改善或实车安全的主张。

### Suggested paragraph for the Discussion

In an exploratory analysis of the four crossed panels, we compared the same two fixed predictors on 192 layouts (768 starts). The per-person model reduced mean absolute error by 0.00322 relative to the eight-network direct ensemble. The paired difference was −0.00322 (95% percentile interval −0.00497 to −0.00136). Direction accuracy increased by 2.77 percentage points (1.18 to 4.35). We resampled complete layouts within panels and kept the four starts and both methods together. Only panel E had an individual MAE interval excluding zero. For rear speed reversals at fixed lateral distance, the models resolved 76 and 74 of 84 pairs, respectively. The difference of 2.38 percentage points had an interval from −5.44 to 10.39. These post hoc comparisons concern fixed predictions from one scripted family. They do not quantify the effect of changing the controller.

## 新算法进展与下一步

F 验证了角度近似会影响测量。积分后，后方单点速度 MAE 从 3.988 降到 1.109 mm/s，但快慢差的 MAE 从 0.527 增到 1.484 mm/s。后方净空响应误差上升 0.614 mm，按布局区间 [0.307, 0.952]。F32 的最小净空实测小驱动 50.79 mm、大驱动 47.49 mm，积分版却估成 49.77 和 50.64 mm。两个动作的最近人都找对了，预测差偏移 4.17 mm，颠倒了 3.30 mm 的真实优势。F32 改变的是前方行人，不能归入后方变速错例。

补做开发区短弧反解后，单点和差值误差可同时下降，但有效方向较原法少对一个，新增三次应减小驱动却选大的错误。T1022 只有 4/8 项过门。无独立 G 组或新政策更新，未采用该候选。T1022 的外层预检持锁曾使首次入口在登记前退出，零写入、零拟合。确认无登记后，单锁入口只登记并执行了一次。该块未向进程开放 GPU，双精度 QR 实际由 CPU 完成；T1019、T1020 退出核对、T1021 冷审及四批重抽使用了空闲 GPU。

优先验证一个可被推翻的假设。两动作各自的净空残差会同时变化，只有误差之差超过真实裕量时才会翻转方向。下一步在开发布局上为四个预测净空估计联合误差分布，对每个候选动作保留两人的相关性，再计算两项最小净空之差的不确定性。和原模型、强直接回归在相同覆盖率下比较，另报全部起点方向、弃判、安全错放与错失。若仅通过弃判提高正确率，或新增唯一安全动作误放，则否决。与 D 已拒绝的训练期真实最近人加权、E 已拒绝的速度差加权分开。未经独立布局验证，不把该设想写成已有结果，不进入 Actor。再补跨控制器或真实传感器旁路验证，才有依据扩大外推范围。

## 交付边界

[Autonomous Robots 的范围](https://link.springer.com/journal/10514/aims-and-scope)明确偏好实机表现，纯仿真须充分描述转向实机的路径。分区按[公开 2025 年中科院升级版表格的下载页](https://cce.ncepu.edu.cn/xzzx/yjsjx1/7632005045644e61a0d12c7bbeff6204.htm)讨论，学校本次认定口径待确认。作者稿为内部修订资料，原 PDF、Word 和附件仍为 A–E，四批汇总在本页单列。通讯作者、作者贡献、资助、利益冲突与数据授权待核签。没有对外提交、上传或推送，远端未核。
