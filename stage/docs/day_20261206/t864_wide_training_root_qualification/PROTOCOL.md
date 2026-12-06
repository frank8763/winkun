# T864 加宽布局两个固定训练根的示范资格

为后续分离扰动数据覆盖和响应权重，先检验 T859 已锁定的两个训练专用根 sector0 及 sector7 在加宽布局能否提供确定性名义续行。只用一份冻结 T786，每根一次，明确重建 T859 的加宽场景、首观测、原积分和目标。原时钟分别为 34,697、64,112 步。只允许实际安全到达作为后续示范资格。T860、T862 和 T863 的四项评估终局不用于训练、不选根、不定幅度。零扰动、零学习、无替补。 [固定角色](../t859_explicit_scene_geometry/PROTOCOL.md) · [跨布局评估](../t863_frozen_wide_transfer/FINDINGS.md)

DART §4 及作者实现借助扰动示范覆盖策略可能访问的状态。论文附录的尺度对照表明，错误的噪声量可能恶化仿真表现。Stage 在增加扰动示范前先验证固定训练控制在该布局具备安全续行。不采用作者的噪声拟合、迭代更新或外部教师。只有两根资格齐备才另立有界的名义与扰动标签配对和分离消融。本轮不作开发闭环结论。 [DART 正文与附录](https://proceedings.mlr.press/v78/laskey17a/laskey17a.pdf) · [作者数据收集实现](https://github.com/BerkeleyAutomation/DART/blob/c6b2a860f393d274da20c0df8be06154b99070f8/experiments/tools/statistics.py#L104-L135) · [预声明消融](../retention_next/PRIMARY_REVIEW.md)

最多 2 原生、98,809 物理步、6 调用。长任务按原已验证 1 MiB 记录槽保留。主算 205 秒含末 25 秒核账，冷审 65 秒且零新增原生，科学外层 440 秒，Release 与索引读回 135 秒，新原件 4 MiB。CPU14 单线程 CPU-only、含 SMT 连续 30 秒隔离、8 GiB 零 Swap、沿用磁盘限额。
