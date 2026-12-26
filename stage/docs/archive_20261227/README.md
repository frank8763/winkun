# Stage 研究归档 · 2026-12-27

本目录用于保存已完成实验的恢复索引与本地清理账本。仓库只收研究代码、协议、摘要和校验记录。原始数据包放在 [GitHub Release](https://github.com/frank8763/winkun/releases/tag/stage-evidence-2026-12-27)，不上传论文稿、投稿材料或本地凭据。

## 研究状态

方案 B 先导已完成 64 个 TRAIN 扰动回合、两次真实 Actor 输出层更新和 48 个配对闭环回合。约束组未达到晋升标准，已回退 A。本批仅打包 T1315 的故障记录及 T1315A 至 T1323 的部分顶层封存记录，不含 EVAL 原始轨迹。T959、T968 和 T969 只含指定的已结项几何与物理轨迹。后续方向和观测检验仅使用已有 TRAIN 记录，没有新增闭环收益证据。双人全程 50 mm 标准不变。见[研究进展](../RESEARCH_STATUS.md)。

## 文件恢复

PLAN.json 固定各分包的相对路径、字节数和 SHA-256。INDEX.json 与 receipts 记录完整远端读回的资产和逐成员核验。只有 REMOTE.json 存在且通过校验，才表示该批恢复索引也已从远端读回。清理范围仅以完成账本为准。新一批归档仅覆盖所列成员。此前备份的资产沿用原索引。

在原 Stage 环境、仓库根目录中运行以下命令，可按 PLAN.json 的原路径恢复单件。命令只下载对应分包，验证整包与成员哈希后写回，已有文件只校验，任何不一致立即停止。需要本机 GitHub 凭据助手、原资源环境和管理核 14。

```bash
taskset -c 14 ./run_stage.sh -B stage/experiments/archive_20261227/archive.py restore 'stage/runs/t817_direction_control/t959_paired/test/slot8/0/geometry.npy'
```

训练、评估及论文生产入口均不由归档工具执行。恢复以前归档的文件请使用相应历史索引和[旧恢复说明](../closeout_20261202/README.md)。

## 已核验的研究记录

- [T1315A 先导](../../runs/t817_direction_control/t1315a_remaining/REPORT.md)保留了失败、回退和原安全线。
- [T1316 全局方向](../../runs/t817_direction_control/t1316_cone/REPORT.md)、[T1317 起点冲突](../../runs/t817_direction_control/t1317_origin_conflict/REPORT.md)和[T1318 观测关系](../../runs/t817_direction_control/t1318_observation_graph/REPORT.md)说明了局部可行与全局可行的差异。
- [T1319](../../runs/t817_direction_control/t1319_sensor_margin/REPORT.md)、[T1320](../../runs/t817_direction_control/t1320_ray_transition/REPORT.md)、[T1321](../../runs/t817_direction_control/t1321_contour/REPORT.md)和[T1322](../../runs/t817_direction_control/t1322_endpoint_margin/REPORT.md)检查了近邻关系与观测扰动。
- [T1323 全共享](../../runs/t817_direction_control/t1323_shared_cone/REPORT.md)有四个冲突子集。[T1324 部分共享](../../runs/t817_direction_control/t1324_output_sharing/REPORT.md)的两种结构各通过 13/13 个几何检验。其[独审](../../runs/t817_direction_control/t1324_output_sharing/INDEPENDENT.json)、[主算](../../runs/t817_direction_control/t1324_output_sharing/MAIN.json)和[判定](../../runs/t817_direction_control/t1324_output_sharing/RESULT.json)随普通 Git 单列，不在此前冻结的 49 包中。

## 工作集边界

仅将 PLAN.json 中标为 t959_paired、t968_pair、t969_scale 的已结项轨迹转为冷存储。旧 T959 绘图、T962 核算、T968 与 T969 的作图和审计、T970 检查及 T973 的历史校验可能依赖原路径，请按需先恢复。其他科研输入、模型、原目录、校验账本及最新工作集保留。当前仓库提供分批恢复能力，单次归档不等于全部历史材料已同步，也不包含用户论文稿件。

TRANSFER_START.json 记录处理前的范围，TRANSFER.json 才是完成凭据。分区空闲量可能受其他程序影响。本批释放量按移除文件的文件系统分配块合计，标称数据量按文件长度合计。
