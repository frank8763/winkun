# T997、T998 夜间接续与收尾

[工作单](OVERNIGHT_20261216.md) · [登记](T997_RATE_AUTHORIZATION.json) · [预测协议](T998_RATE_PROTOCOL.md) · [方法与解释](T998_RATE_METHOD.md)

北京时间 2026 年 12 月 15 日 22:46 提交 stage-t997-rate，PID 42265，startticks 725037。登记 SHA-256 为 3cb72e9f0e1b5e700677615699eb496a8348a3bb7c18b49829f5f70975aabfba。22:49 提交唯一[等待脚本](../../../experiments/t817_direction_control/t997_handoff.sh)，stage-t997-handoff，PID 43042，startticks 740416。它只轮询上述 PID 的身份，不持有写锁，退出和读回通过后接续。不要发第二条链。两批初始内存分别为 12.97 和 15.84 GiB。

## 每轮只接续现有进程

在 winkun 根目录、CPU 14 查看 systemctl --user、journalctl --user 里这两个服务及 stage-t998-rate，核对 PID、startticks、写锁、工人实际亲和、物理核与 SMT、内存和 GPU 计算占用。只读 Phase 资源元数据。遇到冲突仅让 Stage 暂停。T997 的 zero、verify、center、measure 依次有 192、192、192、至多 384 项，前两项为零步。以各角色 RESULT、audit 和退出后的 LOCAL_READBACK 为准。不得把 ATTEMPT 或 DONE 当成已独审结论。

等待脚本在主服务完全退出后核对原件和首轮独审。隔离连续 15 秒后用 t997_readback.py 交叉重建。硬件允许时使用空闲 GPU。若物理支持不足，脚本以 42 返回，保留证据并只做物理总结。否则做 T998 合成与梯度预检，再提交一次 stage-t998-rate。GPU 只用于允许的浮点主算，独立审计在 CPU 上执行，0 次真实 Actor 更新。检查日志里的 T998 REGISTERED 与登记文件 SHA-256 相等。任何故障均留存，不能把非零退出当作已完成，禁止从头重跑。合成预检只在 T997 交叉重建后启动。

## 独审结束后的论文处理

仅在上述服务均退出、写锁空闲、无 STOP 或失败文件、审计与逐件收据完整后操作。检查 t997_rate、t997_report、t998_rate 和 t997_evidence 是否已有完成记录。若有联合收据，直接按收据读回，不再生成。若无联合收据，仅在核验登记时记录的哈希后，从 winkun 根目录运行如下收尾脚本。将 T998_SHA 设为日志中已核对的 64 位值。T997 支持不足时不设该变量。脚本不拟合、不采集、不登记训练或启动服务。

```bash
taskset -c 14 /usr/bin/bash stage/experiments/t817_direction_control/t997_finish.sh
```

[收尾入口](../../../experiments/t817_direction_control/t997_finish.sh)按固定分母重计安全、实测车速、反向判对、同向保留及误差。使用两种原始坐标记录分别核对速率。复核图文、逐件 SHA-256 和所有本地链接。查阅 NEXT_AFTER_T997.md 及独审，检查实际图片，更新 RESEARCH_STATUS.md。若有新块，只按工作单分流。禁止修改封存的 T997、T998、工作单和旧结果，后续说明另立文件。远端未核。
