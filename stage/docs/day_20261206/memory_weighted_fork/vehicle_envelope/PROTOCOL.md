# Stage 整车水平占据核验

复用前轮已审合同的原窄布局和训练底表重置。源锁定为独审和远端逐成员核验后的两份前轮文件、实际 Stage 工厂资产及两份静态底表。主算与冷审各独立做一次相同零步初始化，核初始积分、首包、场景、目标和时钟。记录所有 26 项启用接触掩码的几何与关节谱系。前轮分别核原铰链及已审任意转角圆界。后轮要求为单独驱动铰链，同轴圆柱的中心偏移与轴差各小于 1e−7，以两倍轴心偏移及四倍包围半径乘轴差外扩投影。固定几何以实际车体系投影核对，合并外向取整的水平区间。主算从车体几何索引及向量投影得结果，冷审从全几何反查父体，独立逐轴投影和箱角枚举。任何来源、身份、拓扑、对齐或主审不一致即收尾。 [前轮独审](../front_steering_geometry_contract/FINDINGS.md) · [原固定根零步](../northeast_cluster_zero_step_readback/FINDINGS.md)

2026-12-07 复核 MuJoCo 3.3.3 对铰链、局部几何和圆柱尺寸的定义及作者接触实现。轮轴形状对称只支持本处平面占据范围。整车矩形可因合并空隙而保守，运动中侧倾及俯仰、非水平接触和完整导航终局另需证据。此核验用于离线静态来源准备。原东北固定根按原结果关闭。 [模型参考](https://mujoco.readthedocs.io/en/3.3.3/XMLreference.html#body-geom) · [原生接触实现](https://github.com/google-deepmind/mujoco/blob/3.3.3/src/engine/engine_collision_primitive.c) · [连续位移界](https://lavalle.pl/planning/ch5.pdf#page=17)

总科学墙钟 235 秒，入场窗口 120 秒，两角色同时各最多 80 秒。零完整回合、物理步、策略前向、采样、优化器和验收。原 CPU 池内主算 CPU14、冷审 CPU15，各单线程 CPU-only。共享服务持有 Stage 实验锁，允许两个逻辑 CPU，配额为两个核，服务内存上限 8 GiB、零 Swap，受已有 slice 上限约束。启动前由 Stage 资源守卫连续采样至少 30 秒，检查整组 SMT 物理核。运行中发现重叠则终止并保留记录。两个独立工厂目录分别保存结果，统一核对 PID 与 startticks。增量 2 MiB、单件 192 KiB，沿用既有 Stage 准入和盘限。独立结果汇总后留 150 秒做 Stage Release 逐成员与索引读回。
