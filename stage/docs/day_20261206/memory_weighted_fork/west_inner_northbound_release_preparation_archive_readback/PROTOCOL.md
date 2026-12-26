# 西侧内带原件定时备份读回

唯一输入为西侧内带北向准备的已封存 23 件原件及其本地 SHA 清单。科学主冷结果和两次已结束传输均原样保留。首次传输止于原读回截止，恢复止于 30 秒含 SMT 隔离准入。此后仅在新的干净窗口提供一次传输入口，另列工作目录、归档索引、读回收据和重试日志。旧重试日志也作为冻结原件归档，不因新请求失败而追加。使用既有 Stage Release，逐件校验远端 tar 成员内容及索引，再对本地 SHA。 [原清单](../west_inner_northbound_release_preparation/LOCAL_ORIGINALS_PENDING_READBACK.json) · [原退出](../west_inner_northbound_release_preparation/TRANSPORT_EXECUTION.json)

最多 120 秒等待 Stage 保留核从占用转为清空。若整个等待起始 45 秒都清空，可在该窗口进入。传输服务固定 CPU 14 单线程及全 SMT 30 秒持续隔离，准入 40 秒，传输与读回 150 秒，服务上限 195 秒，遇重叠暂停本服务的传输子进程。沿用 8 GiB 零 Swap、runs 9.95 GiB 加 128 MiB 预留与盘余 >40 GiB；归档及新增最多 2 MiB。单次恢复，不延时。无科学执行、原生步、Actor 调用或学习。无可用窗口或读回失败时保留本地原件与失败收据。
