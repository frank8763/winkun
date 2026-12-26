# T958 接续工作单

T957 独审通过，16 对大角度全部丢失，满驱满转也全部错过。根据 [T958 协议](T958_SPEED_PROTOCOL.md)，只在新空场训练卡检验减速是否改善同程转向和真实进圈。单次 64 条，物理后停止，不管结果均不追加实验。禁止重启任何旧块。

01:28:57 起主链 shell 773594，预检 773599/startticks 31806578 未通过资源 guard 前仅等待，锁退出后主链自动提交唯一用户服务 stage-t958-speed。先读状态、systemctl、journal 过滤 PASS/REGISTERED/Error、锁和 START 等，不并发重发。若等待限额到期且链已退出，必须先确认无登记、无目录、无任何服务和进程，再在恢复隔离时允许唯一尚未执行的登记和服务。默认 app.slice、AllowedCPUs=8-15,24-31、MemoryMax=14G、MemorySwapMax=0、RuntimeMaxSec=10800，taskset -c 14 执行 t958_chain.sh。若有尝试只可收尾。绝不绕过隔离。旧工作单不要再写。

冷审结束用 t958_speed.exited 核对 20 个 START，并读回每项 SHA-256，另查 measure/SAMPLING.json。已有待校验图表脚本 t957_958_figure.py，待 T958 全部完成后才可执行 report，查看 RETURN.png 并如实完成 T958_SPEED_RESULTS.md 和 OVERNIGHT_EVIDENCE_20261215.md 后运行 seal。只用 taskset -c 14，单线程，原 mk_mujoco Python -B。图表为事后零物理展示，单列两块不同任务的结果，注明原件版本、未核远端。随后仅推进论文证据表、方法及局限，不再启动物理。北京时间九点后首次唤醒汇总并关闭当前心跳。
