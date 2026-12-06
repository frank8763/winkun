# T871 窄布局的匹配覆盖消融输入

T870 在加宽布局缺同场景学习前安全的双旧基线。回到具备真实旧碰撞失例和同模型保新证据的 T858 窄布局工作点，仅为分离训练数据覆盖与响应权重准备三臂输入。固定 T850 和 T853 已独审的两个训练根及名义、正、负记录。原 T858 回放两臂的全量训练和验收无重做。仅用训练侧记录产生行清单。 [T870 接续](../t870_wide_parent_old_baseline/CONTINUATION.md) · [T850 两根](../t850_t786_two_response_families/FINDINGS.md) · [T858 联合闭环](../t858_frozen_response_panel/FINDINGS.md)

每根用三条轨迹共有并且在强制命令之后的决策窗口。只允许同一 100 步时钟。将相邻两行可用起点等分八段，选各段以整数取下界的中点，确保时段不重叠；未达八段即资格不足。中心普通回放在每段取名义的两条相邻命令，扰动普通回放及响应加权共用每段首行的正、负两侧命令。各臂共 32 标签，等家族权重，家族内相等。中心第二条相差 100 步即 0.2 秒，该时机差在后续解释中保留。保存全部固定行的饱和读数、执行差、索引和因果前缀引用。不按照幅值、饱和或任何结果替换时段；两个根的扰动实际命令差须均可分辨。后续有限步须另锁共同父 W′、PPO 样本、剂量和验收，当前不运行模型或做拟合。

## 一手资料复核

TaSIL 的 MuJoCo 实验对 BC、DART、DAgger分别加一阶损失，用外部预训练 SAC 专家、各自的机器人状态和长轨迹。DART 作者采集器分别保存真实采样命令与意图命令，支持记录实际训练覆盖。Simchowitz 等展示集中示范即使在收缩动力学中也可产生严重闭环偏差。这里只采用 Stage 的既有确定性实执行命令，在同一个续学工作点测试覆盖与响应损失两个效应，不采用作者代码、探索剂量、外部教师或奖励。 [TaSIL 实验与原文](https://papers.neurips.cc/paper_files/paper/2022/file/7f10c3d66c3b7863a9cda255dcac5bb7-Paper-Conference.pdf#page=9) · [DART 作者采样](https://github.com/BerkeleyAutomation/DART/blob/c6b2a860f393d274da20c0df8be06154b99070f8/experiments/tools/statistics.py#L95-L128) · [集中示范反例](https://proceedings.mlr.press/v291/simchowitz25a.html)

主、审各 35 秒，科学外层 250 秒，备份及逐项读回 110 秒，新原件 1 MiB。零新模型、原生、物理、优化器。CPU14 单线程 CPU-only、含 SMT 连续隔离 30 秒、8 GiB 零 Swap、原限额。开发与留出只验收。
