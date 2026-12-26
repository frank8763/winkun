# 12 月 16 日　固定速度检验的收尾

本条取代此前日间工作单的在途部分。T1006、T1007 已结案。[结果](T1007_SPLIT_RESULTS.md)及[方法稿](T1007_METHOD_CN.md)均已写好，前者联合读回为 5591c0525b6bc71c34868c5b614fba862ecb56d32980ac0c73bdc5730844547d，后者单文件 SHA 为 897d4fe0fdb4fade4766da7dc6cad0b1df3458b42dd9e208d814f252bb898fe5。原初始化故障不重启。T1007 直接、排序、分人 RMSE 分别为 0.05424、0.05001、0.02683，其中有效小驱动方向仍错 4/80，三臂唯一小安全的 8 例三者均对。

## 只有一条活动链

[协议](T1008_TIMING_PROTOCOL.md)和[一手来源](T1008_TIMING_SOURCES.md)已锁。后续两个有界块已全部分配，无追加。安全强化学习和 Actor 更新均不允许，不跑全场或接相机。按用户最新指令使用 15 分钟心跳，15:00 后第一次唤醒在本聊天汇报。已有在途工作只收尾，汇报且所有工作结束后暂停这轮心跳。

* stage-t1008-timing 36945 / 758007，T1008_TIMING_AUTHORIZATION.json SHA a5fe640cc75dcf812a119cf19f0919f4094b8244f8263ada742bc1328df98603。仅用 Stage 独立服务，按 8+8 槽完成固定速度 48 个新布局三臂。双零步各 192 已通过。只有 t1008_timing/LOCAL_READBACK.json 实际存在及身份退出才算完成。
* stage-t1008-handoff 37398 / 774421，[脚本](../../../experiments/t817_direction_control/t1008_handoff.sh)等物理身份退出，不占写锁，调用 t1008_readback.py 一次，检查 t1008_report/DETAIL.json 与 LOCAL_READBACK.json。支持通过才登记 stage-t1009-transfer 一次。[T1009_CODE_LOCK.json](T1009_CODE_LOCK.json) SHA 3d418441459c626c952672a2b11ba0e4f03e0d7388b1db114c7671ec8a56ed3d。T1009 无拟合，直接读冻结系数。任何在途服务或登记只接续，不再手发任何实验或新等待服务。失败查对应服务 journal、FAIL*、STOP、已发及缺测，保留失败，禁止补发。
* 若上述链及 T1009 已全部退出，核对唯一写锁、各 PID/startticks、CPU 8–15、24–31、同胞、内存和 GPU，Phase 只读资源元数据。T1009 的 t1009_transfer/LOCAL_READBACK.json 存在后，若还没有 t1009_evidence 和 T1009_TRANSFER_RESULTS.md，执行一次下述报告程序。该程序只核对已存预测及分母，核 78 个阶段进程、收据、速率、逐对身份、SHA、图和链接。它不启动实验。若只缺报告且程序报错，保留故障并只修复独立报告代码，禁止改封存输入、改算法或重跑实验。

```bash
export STAGE_REPO_ROOT="$PWD" STAGE_RUN_ROOT="$PWD/stage/runs" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
taskset -c 14 /home/linghu/miniconda3/envs/mk_mujoco/bin/python3 -B stage/experiments/t817_direction_control/t1009_report.py
```

检查实际图 T1009_TRANSFER.png、联合 t1009_evidence/LOCAL_READBACK.json。按结果在 RESEARCH_STATUS.md 顶部留准确记录，另立必要的简短论文讨论。重点比较 T1007 与 T1009 事前门槛的差异，后者主层为全部同速反转，未换束仅单列。分别说明真实速度恒定与估速误差、横距和过线时序未解耦、近远标签规则能命中多少、前后反转及同向双中与得失、尾部或截断、仅小驱动安全及原控制安全、两次独立实测速率、碰撞超时越界缺测、策略实际更新为零、资源让行与远端未核。拒绝宣称闭环收益或领先。无证据更新时保持安静。
