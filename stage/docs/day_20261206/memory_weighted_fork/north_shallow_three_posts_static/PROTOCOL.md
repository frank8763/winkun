# 北侧浅斜三柱静态资格

唯一采用已锁定训练根及种子 202612100712。主算和冷审独立复核 94 条覆盖、20,816 盒，保持 0.25 米整格、早晚段和起终点各 0.65 米门。核同一初始航向下的 26 项车辆包络、全部 21 项障碍及四边界。两段全车净空须为正，场界、参考路线、目标净空分别至少 0.30、0.30、0.50 米。使用原 48 束角表与前置原点，六包逐束比对，保持前柱首见、末柱起点不得早见及末两探针首见门。保留最紧排重盒、逐车体几何净空及完整射线首返回。主算用固定版本 MuJoCo 几何射线接口，冷审用独立解析求交。二者与已锁读数逐项一致后才通过。原生初始化、物理、模型前向和优化器均为零。 [完整合同](../remaining_regions_after_north_rank11/STATIC_ZERO_STEP_DRAFT.md) · [输入锁定](../remaining_regions_after_north_rank11/DRAFT_ROOT_LOCK.json)

CPU14/15 各单核单线程、CPU-only、连续 SMT 隔离 30 秒、8 GiB 零 Swap、原磁盘门。准入 120 秒、角色各 85 秒、总限 240 秒、原件 2 MiB、单件 192 KiB。第二卷全件和索引远端读回 150 秒、准入 40 秒。静态任一门失败即结案。只有主冷一致、登记身份退出及全件读回后才进入另行登记的零步。心跳保持停止。

本块校验有限姿态域内的几何可行性。第 11 格双端点都过墙并超时，几何通过与闭环到达是各自的读数。Wang 等人的连续碰撞基准记录了离散采样及保守判定的局限，本块沿用原连续段外包及零步独立原生读数。采用 MuJoCo 3.9.0 已有原语接口。 [第 11 格反例](../north_rank11_wall/endpoints/FINDINGS.md) · [Wang 等作者实现与基准](https://github.com/Continuous-Collision-Detection/Tight-Inclusion) · [MuJoCo 射线实现](https://github.com/google-deepmind/mujoco/blob/3.9.0/src/engine/engine_ray.c#L3712-L3743)
