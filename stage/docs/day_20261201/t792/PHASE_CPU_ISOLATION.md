# Stage 和 Phase 的物理核分配

2026-12-01 北京时间 11:15，机器上 CPU 8–15 与 24–31 分别成对共享八个物理核。Stage 的 `stageovernight.slice` 已设 `AllowedCPUs=8-15`。Phase 的多数计算进程已只允许 CPU 0、1 或 5。至少一个 Phase 启动 shell 的允许列表依然是 0–31，且之后还有宽亲和范围的子进程出现。上次 Stage 因此暂停约 748 秒，直至预设外层截止。

稳定隔离应由 Phase 的启动入口把整个任务放入专用 systemd service 或 scope，并由其 slice 的 cgroup v2 cpuset 设 `AllowedCPUs=0-7`。如果 Phase 需要 SMT，可在同一 slice 允许 `0-7 16-23`。启动 shell、等待进程和 worker 全部进入这个 cgroup，Stage 继续使用 8–15。由各自的任务管理者调整各自的启动入口，现有 Phase 进程按其原流程退出。只给 worker 设置 affinity 时，外层 shell 仍可能把新进程启动到 Stage 物理核上。

若 Phase 启动器另外调用 `systemd-run` 创建独立服务，每个服务都应显式指定同一个 Phase slice，因为这些服务由 systemd 启动，进程层级不一定是启动 shell 的子树。配置应只作用于 Phase 专用单元，浏览器和其他任务继续使用各自的 scope。

启动前从 `systemctl --user show` 取两个运行单元的 `ControlGroup`，核对对应的 `cpuset.cpus.effective`，再扫描各自进程树每个线程的 `Cpus_allowed_list`。按 `physical_package_id` 和 `core_id` 比较物理核集合，两者必须无交集。对处于浏览器 scope 的 Phase 全范围启动 shell，也要确认其已被专用 scope 接管，或已正常退出。连续 30 秒的观察作为对进程归属的复核，科学工作计时在这一门通过后才开始。

[systemd 的 AllowedCPUs](https://www.freedesktop.org/software/systemd/man/latest/systemd.resource-control.html#AllowedCPUs=) · [Linux cgroup v2 的 cpuset](https://docs.kernel.org/admin-guide/cgroup-v2.html#cpuset)
