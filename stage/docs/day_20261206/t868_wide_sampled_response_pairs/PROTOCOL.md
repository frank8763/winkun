# T868 加宽布局训练根的固定等幅纠偏配对

只用已冷审且完整备份的 T866 轨迹和 T867 定稿。固定 sector0 第 100 个、sector7 第 190 个零基决策，每根先负后正，仅一次已核准的转向 ±0.05，保持原油门。每条从该根的 T859 加宽初态出发，按 T866 的冻结 T786 与原随机流自主重生到分叉。分叉前命令、观测、位姿、循环状态、随机创新量与持有摘要逐位一致才执行。强制步也使用当步创新量来生成并保存策略原提议，随后仅由同一冻结策略依本分支实际历史续行。 [T866 冻结对照](../t866_wide_matched_sampling_support/FINDINGS.md) · [T867 入口资格](../t867_sampled_fork_entry/FINDINGS.md)

每根两侧须均完整安全到达，且干预之后的重叠自主实际命令至少一行有差异。比较以原生决策时间对齐，同序号创新量逐位相同，强制步及单侧尾段排除。分别保存策略均值、创新量、提议和执行命令。碰撞、越界、模拟时限和行政缺测分别计数；不换样本、重启、更新 Actor 或使用开发验收数据。该采样检验随机控制的训练数据资格，确定性监督标签策略和闭环保旧保新须另立实验。

## 2026-12-06 一手证据

TaSIL §3 命题 3.1 把低阶失配与闭环偏差的联系建立在增量稳定性条件上，作者代码的一阶模式直接匹配导数。DART 的采集器在闭环运行时保留采样执行与未扰动意图。Simchowitz 等的 COLT 2025 反例说明即便动力学收缩，集中示范也可导致长时域误差放大。这里保留原随机流与同一扰动步，实测支持和差异，不移植任何作者代码、专家模型、延时或奖励规则。Stage 是具有实际接触终止、120 维因果输入与限幅动作的车辆系统，观测到有限差值不能建立 TaSIL 的局部稳定条件。 [TaSIL 正文 §3](https://papers.neurips.cc/paper_files/paper/2022/file/7f10c3d66c3b7863a9cda255dcac5bb7-Paper-Conference.pdf#page=4) · [作者损失实现](https://github.com/unstable-zeros/TaSIL/blob/4b10cb71a220dac0cf961618b8d68580c4779722/imitation_learning/__init__.py#L43-L79) · [DART 作者采集](https://github.com/BerkeleyAutomation/DART/blob/c6b2a860f393d274da20c0df8be06154b99070f8/experiments/tools/statistics.py#L95-L128) · [COLT 反例](https://proceedings.mlr.press/v291/simchowitz25a.html)

四条原生上限 197,618 步，至多 8 次原生接口调用含启闭及两项零步检查。原上限 34,697／64,112 步，单份 1 MiB，新原件 7 MiB。主算 270 秒含末 35 秒核账，冷审 90 秒零新增物理，科学外层 540 秒，备份与索引全量读回 150 秒。CPU14 单线程 CPU-only、含 SMT 资源连续隔离 30 秒、8 GiB 零 Swap、沿用已有盘限额。完整与部分原件都保留。
