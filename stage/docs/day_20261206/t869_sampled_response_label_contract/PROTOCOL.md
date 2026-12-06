# T869 已安全完成的加宽分叉标签合同

以 T868 两根四条已独审原件为唯一新索引来源。沿用 T853 的共同权重，每个根总重 1/2，组内等权。按两侧共同决策起始步对齐，保留全因果前缀，排除强制步及单侧尾段。预期 sector0 102 对和 sector7 190 对。两臂未来若作普通回放和响应加权，必须共享一份被冻结的实执行命令、起始步和权重合同。此处只把经过终局验证的采样执行写入标签清单。 [T868 结果](../t868_wide_sampled_response_pairs/FINDINGS.md) · [T853 确定性清单](../t853_t786_matched_response_manifest/PROTOCOL.md)

对于同序号创新量，两侧裁剪前原始命令差应与各自网络位置的差一致（容许 float64 舍入误差）。逐根逐轴统计实际 float32 命令的幅度、饱和、零差状态和相对去噪位置差的变化。无噪位置裁剪结果仅作标签诊断，安全终局对应真实采样执行。即使两臂采用相同输入和标签，把响应项增重是否改善闭环仍需前瞻有界试验。 [TaSIL §3](https://papers.neurips.cc/paper_files/paper/2022/file/7f10c3d66c3b7863a9cda255dcac5bb7-Paper-Conference.pdf#page=4) · [DART 作者采集](https://github.com/BerkeleyAutomation/DART/blob/c6b2a860f393d274da20c0df8be06154b99070f8/experiments/tools/statistics.py#L95-L128) · [Zhang 等 v5 附录 D](https://arxiv.org/html/2507.09061v5#A4)

仅锁定指向原件的索引、SHA 和诊断汇总。开发和留出终局保持验收角色。加宽真实遗忘需要同布局学习前的旧能力基线，另核 T786 的原父检查点来源。主、审各 35 秒，科学外层 250 秒，远端核验 110 秒，新原件 1 MiB。零新原生、模型前向、梯度或优化器。CPU14 单线程 CPU-only、含 SMT 连续隔离 30 秒、8 GiB 零 Swap、原盘限额。
