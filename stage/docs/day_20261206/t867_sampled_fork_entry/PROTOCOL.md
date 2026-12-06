# T867 加宽随机分叉入口资格

固定沿用 T866 两条原件、原 Actor、随机种子、较低中位决策（sector0 为 100、sector7 为 190）和 T850 的 ±0.05 转向。仅离线核对原件及实际 float32 等幅资格。用真实 Session.step、原观测历史和原循环 carry 重构分叉决策，在模拟器接收命令的入口以捕获器中止，保存其收到的命令、Actor 仍消费的创新量和下一 carry。四个入口探针都截止在物理调用之前，无真实环境、副本重置或优化器。两侧都要保留同一时点的提议和下一创新序号。冷审从原始归档独立重建，零原生交互。 [T866 固定续行](../t866_wide_matched_sampling_support/FINDINGS.md) · [分叉预案](../t866_wide_matched_sampling_support/PAIRED_BRANCH_NEXT.md) · [T850 既有幅度](../t850_t786_two_response_families/PROTOCOL.md)

本阶段使用捕获器验证实际接口接线，配对闭环恢复仍须真实分支。任一根无法实现执行精度下的等幅转向则按原结果保存，无替代时点或幅度。主、审各 65 秒，科学外层 300 秒，备份逐项读回 110 秒，新原件 512 KiB。CPU14 单线程 CPU-only、SMT 连续隔离 30 秒、8 GiB 零 Swap、原盘限额。 [T866 文献及采样同步依据](../t866_wide_matched_sampling_support/PROTOCOL.md)

Glasserman 与 Yao 的同步规则要求随机变量按相应事件消费。这里即使覆盖一个控制命令也在同一决策序号消费创新量。DART 作者采样同时记录意图动作和实际动作，支持在资格报告中保留两种读数。这里使用 Stage 已有的单次转向、动作限幅与实际因果历史，采样对照没有训练循环或专家。Zhang 等 v5 的 Humanoid-v5 反例显示激进协方差整形可能退化，此阶段沿用原幅度和不可替代的预定分叉位置。 [随机变量同步](https://business.columbia.edu/sites/default/files-efs/pubfiles/4261/glasserman_yao_guidelines.pdf#page=8) · [DART 作者采样](https://github.com/BerkeleyAutomation/DART/blob/c6b2a860f393d274da20c0df8be06154b99070f8/experiments/tools/statistics.py#L95-L128) · [Zhang 等 v5 图 2](https://arxiv.org/html/2507.09061v5)
