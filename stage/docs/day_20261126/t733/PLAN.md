# T733 首个更新块冻结闭环诊断

先于新仿真固定：同T732的12个原始训练起点；训练前initial checkpoint、首轮64Actor/128Critic后model_0两份已存模型。每个12fresh+12exact，合计48条science/76cmd，0训练/梯度/optimizer。最终1536Actor模型在同12项的完整0/12结果从T732 audit PASS逐SHA复用，不再跑。原有带噪训练24条不能冒充确定性对照。

主问题为首次更新块是否改变同reset闭环结果：逐ID安全到达/碰撞/超时/最终与最近距离、动作饱和；不按新结果更换checkpoint或任务。若两者都0/12，只能报告成功率无改善，不能声称更新降低了成功率。exact不是独立任务样本。初态native/scene/goal/完整观测/历史对齐，全数组/积分/zero carry/density/full payload/exact独立审计。

每臂600s main+180audit+60close，准备180、local snapshot180、最终180；最坏约37分钟，比今日20:15native/21:00更早的本组40/44分钟absolute绑定。7workers CPU8..14、driver15、8physical800%Nice19/8GiB noSwap/CPUonly。Phase只资源metadata，冲突只暂停自己的注册Stage组，时间不延。

own96MiB/child48MiB及16MiB元数据，T732原输出+本postmortem+T733 <=原T732已授权1280MiB预留；9.5GiB准入+128MiB余量/10GiB硬限不提高，free40GiB、所有原件0删除。physics按完整原horizon×4另登记；campaign剩余独立核算，不改旧Actor4096或T732已消费账。准备前全旧root/driver/helper/workers/finalizer/postmortem实际退出守卫；全历史11353SHA扩T732全raw/checkpoint/原guard源码及postmortem全输出/新源码。预检0physics0optimizer、真实两模型worker加载/取消、helper和corrupt payload拒绝通过后唯一注册/本地精确Git tree/launch；不依赖网络或外部heartbeat。独立离线finalizer，全部真退后交付，不自动开训练。
