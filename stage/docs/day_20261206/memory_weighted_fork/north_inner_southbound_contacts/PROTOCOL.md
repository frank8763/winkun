# 南向碰撞末段的两分支接触重建

锁定两条已存冻结分支的全步位置与原终局，零新增物理步。只在数据副本重建每臂碰撞末步与此前 100 步的世界接触。主算用 mj_forward，冷审用 mj_fwdPosition。沿用 Stage 原生车体与非地面障碍的碰撞筛法与 2 毫米距离门，报告首次重建接触、最后采样接触以及具体几何配对。另核终止时偏离名义中线、航向及末距。接触来自重新计算的姿态，原生标志保持原有结论，若两者没有共同接触则保留缺测依据。端点证据只供后续诊断。 [原两端点](../north_inner_southbound_endpoints/FINDINGS.md) · [MuJoCo 位置与接触](https://mujoco.readthedocs.io/en/3.9.0/computation/index.html#simulation-pipeline) · [实现](https://github.com/google-deepmind/mujoco/blob/3.9.0/src/engine/engine_forward.c)

主审各固定训练底表零步初始化一次，最多各 202 次位置接触正向查询，零完整回合、物理步、策略前向、更新、采样和独立验收。CPU14／15 并行，各单线程 CPU-only，含 SMT 物理核 30 秒连续分离，隔离等待上限 120 秒，角色上限 85 秒，总科学预算 230 秒，备份读回 150 秒。服务合计 8 GiB、零 Swap，新增 2 MiB，单件 192 KiB。
