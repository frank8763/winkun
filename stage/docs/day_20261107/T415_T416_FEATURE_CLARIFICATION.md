# T415/T416冻结特征的准确解释

2026-11-07源码复核，0native/0Adam。原始源、协议、metrics及已备份证据不覆盖。

实际data实现对N行观测调用`core(encoder(normalized)[:,None])`，输入形状N×1×features。每一行从零hidden运行长度1 GRU，得到16维辅助特征；并未在N个时间点之间carry hidden。拼接原120维归一化输入后仍为136维。原120字段包含已记录的因果历史信息，因此没有未来泄漏，但不能将附加16维称为整轨迹重建的真实recurrent belief，也没有Markov充分性保证。T415和T416两轮实际表示完全相同。

因此这两轮应称固定当前观测特征价值pilot；其loss、权重和多步信号变化均不能证明已获得部署循环Actor所需的价值，更不能证明六米稳定。若今后价值用于循环策略，必须重新注册与实际完整history/更新后参数一致的状态重建，不能直接复用这两个头并声称合同已过。

T417拟检验可训练循环表示，必须通过真正整history sequence与逐步step的对齐预检，不沿用这里的length1辅助状态作为student hidden。
