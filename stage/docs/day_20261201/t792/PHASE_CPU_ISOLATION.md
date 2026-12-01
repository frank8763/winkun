# Stage 和 Phase 的物理核分配

2026-12-01 北京时间 11:15，机器上 CPU 8–15 与 24–31 分别成对共享八个物理核。Stage 的 `stageovernight.slice` 已设 `AllowedCPUs=8-15`。Phase 的多数计算进程已只允许 CPU 0、1 或 5。至少一个 Phase 启动 shell 的允许列表依然是 0–31，且之后还有宽亲和范围的子进程出现。上次 Stage 因此暂停约 748 秒，直至预设外层截止。

同日 11:24 的探针进一步证实，用户 manager 没有拿到 `cpuset` 控制器。系统根 cgroup 列出 `cpuset`，但根的 `cgroup.subtree_control` 和 `user@1000.service` 下的 `cgroup.controllers` 只有 `cpu memory pids`。Stage slice 的 `EffectiveCPUs` 为空，运行中的测试服务也没有 `cpuset.cpus.effective`。带显式 `CPUAffinity=15` 的 Stage 测试服务实际亲和是 CPU 15。由此可知，当前用户服务的执行亲和有效，而已声明的 slice 掩码没有形成内核 cpuset 硬边界。

## 本机可用的 Phase 启动层配置

由 Phase 侧在自己的正常切换窗口，把**最外层任务入口**交给单独的用户 service，用 `CPUAffinity=0-7`。替换工作目录、入口和原运行参数。浏览器 scope 内旧的 Phase 启动器应先正常退出，这条命令只影响新服务。

```bash
systemd-run --user --service-type=exec --slice=phasework.slice \
  -p 'CPUAffinity=0-7' --unit=phase-launch.service \
  --working-directory=/absolute/path/to/phase-workspace \
  -- /absolute/path/to/phase-launcher [args]
```

持久单元在 `[Service]` 下设置 `Slice=phasework.slice`、`CPUAffinity=0-7`、`WorkingDirectory=` 和原来的 `ExecStart=`。在这个配置下，普通子进程继承启动亲和。启动器若另用 systemd 派发独立服务，每条派发命令都同时指定 `--slice=phasework.slice` 和 `-p 'CPUAffinity=0-7'`。持久 worker 单元用同样的两项设置。Phase 需要 SMT 时，每个 Phase 单元可以改用 `CPUAffinity=0-7 16-23`，内部 worker 可以再缩窄。

这个方案的约束是进程亲和，Phase 程序若主动改绑核，可能扩大继承的掩码。需要内核强制上限时，由管理员让系统管理器的专用 Phase slice 实际使用 cpuset，或给用户 manager 配好 cpuset 委派，再为 Phase 专用 slice 设置 `AllowedCPUs=0-7`。须在**运行中的单元**读到预期的 `cpuset.cpus.effective` 才算硬边界生效。仅安装一个用户 slice 文件不能补齐缺失的控制器。本次未修改系统或 Phase 单元。

## 验收

1. Phase 侧先以无科研工作的探针验证实际的启动方式。Stage 使用自己的服务设置测试。两个探针到期自动退出。Stage 仅执行了自己的短元数据探针。

   ```bash
   systemd-run --user --unit=phase-affinity-probe.service --slice=phasework.slice \
     -p 'CPUAffinity=0-7' /usr/bin/sleep 90
   systemd-run --user --unit=stage-affinity-probe.service --slice=stageovernight.slice \
     -p 'CPUAffinity=8-15' /usr/bin/sleep 90
   ```

2. 两个单元处于 active 时，核对单元 cgroup、进程实际亲和和硬边界状态。若配置了管理员级硬隔离，有效 cpuset 必须明确读得，且不超出本侧掩码。本机使用亲和方案时，以每个线程的实际亲和为准。

   ```bash
   for unit in phase-affinity-probe.service stage-affinity-probe.service; do
     systemctl --user show "$unit" -p ActiveState -p ControlGroup -p MainPID -p CPUAffinity -p EffectiveCPUs
     pid=$(systemctl --user show "$unit" -p MainPID --value)
     test "$pid" -gt 0 && awk '/^Cpus_allowed_list:/ {print FILENAME, $2}' /proc/"$pid"/task/*/status
     cg=$(systemctl --user show "$unit" -p ControlGroup --value)
     test -n "$cg" && test -r "/sys/fs/cgroup${cg}/cpuset.cpus.effective" &&
       cat "/sys/fs/cgroup${cg}/cpuset.cpus.effective"
   done
   systemctl show "user@$(id -u).service" -p DelegateControllers
   lscpu -e=CPU,CORE,SOCKET,ONLINE
   ```

3. Phase 正式按新入口启动后，再检查真实任务，而非用探针代替。把下面的路径设为真实 `phasework.slice` 的 `ControlGroup`。逐个核对 cgroup 层级内进程所有线程的 `Cpus_allowed_list`，Phase 应为 0–7 或 0–7 与 16–23 的子集。Stage 的审计或传输服务应为 8–15 的子集。

   ```bash
   cg=$(systemctl --user show phasework.slice -p ControlGroup --value)
   test -n "$cg" && find "/sys/fs/cgroup${cg}" -name cgroup.procs -exec cat {} + |
     sort -un | while read -r pid; do
       awk '/^Cpus_allowed_list:/ {print FILENAME, $2}' /proc/"$pid"/task/*/status
     done
   ```

4. 在 Stage 仓库根目录用以下只读命令检查旧 Phase 启动进程有无漏在专用 slice 外。全体掩码按物理核换算后交集必须为空。输出出现 `Stage admission waits` 表示仍有重叠。短探针、正式 Phase 进程及 Stage 实际单元的结果一起确认后，记录连续 30 秒无重叠，再启动离线审计。

   ```bash
   PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 stage/experiments/night_20261130_1201/stage1130_resources.py
   ```

[systemd 的 AllowedCPUs](https://www.freedesktop.org/software/systemd/man/latest/systemd.resource-control.html#AllowedCPUs=) · [Linux cgroup v2 的 cpuset](https://docs.kernel.org/admin-guide/cgroup-v2.html#cpuset)
