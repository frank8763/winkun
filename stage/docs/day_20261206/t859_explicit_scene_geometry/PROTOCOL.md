# T859 实际加宽布局的六重置身份资格

T851 只改请求参数的零位配置和 T792 实际场景相同。T859 在逐位复现同一窄布局后，明确调用已有 Stage 原生加宽操作，将同一圆障碍沿世界 x 平移 +0.60 米。幅度取自原 T331 场景定义。六个任务角色、起点、目标和时钟沿用原合同。各角色用新初始化的环境，只做一次显式平移，核对同一已知加宽场景 SHA、真实障碍坐标、积分逐位不变及安全重置。训练两根和四验收根保持原角色。 [零位无效](../t851_zero_offset_scene_identity/FINDINGS.md) · [原场景预注册](../t849_t792_saved_recovery_provenance/REPLICATION_PREREGISTRATION.md) · [Stage 加宽函数](../../../experiments/t331_policy_prefix_retry/recorder.py)

MuJoCo 的正式 API 将 mj_setConst 定义为重新设置与 qpos0 对应的模型常量。Stage 工厂随后恢复积分、计算几何及接触并刷新原因果观测历史，重置后核对实际几何及历史。Procgen 的场景总体泛化评估依赖训练和评估划分。这里使用历史已存在的第二布局，先证明实际几何分开并保留历史暴露标签，不能作为谱系未见布局或场景族泛化结论。 [MuJoCo API](https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html#mj-setconst) · [Procgen 原文入口](https://proceedings.mlr.press/v119/cobbe20a.html)

主算和冷审各最多六次初始化，各 60 秒。科学外层 310 秒，逐成员 Release 与索引读回 125 秒，新原件 2 MiB。零策略前向、梯度、原生、物理或优化器。CPU14 单线程 CPU-only、含 SMT 连续 30 秒隔离、8 GiB 零 Swap、沿用磁盘限额。任何重置失败固定报告，不替换。几何资格独立于后续冻结旧新能力和独立训练种子复验。
