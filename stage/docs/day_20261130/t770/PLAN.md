# T770：四条变化轨迹的保存数据诊断

用户要求“下一项开始，跑完之后我看看效果，然后再做打算”。只分析T769所有且仅有的4个已变化动作案例，与同一锁定T703参考对齐。没有新模型加载/forward/backward/optimizer/closedform/native，不能产生新导航成功，也不能当作新疗效实验。

预声明输出：逐位首次raw命令/float32执行命令/观测/pose差异，首次差异前观测是否一致、原生tick、共同决策前缀中的命令最大差异和XY偏移、各自终点差异与终止类别/实际积分成本。原生tick不擅自换成不同运行时单位；同决策比较必须同时报告tick网格是否相同。首次观测分歧后的动作差异混合策略作用与诱导轨迹/历史变化，无法作同状态因果分解。终点差异是各自episode终点，不是同一物理时刻。

固定读取4对数组和原输入SHA，不扫时间窗/阈值/seed、不请求新反馈，不把微小误差或一条碰撞解释成模型容量/多模态/安全机制的确诊。独立audit不用主分析函数，逐行字节比较和Python scalar算术核主要指标。

CPU15/Nice19/RAM512MiB/noSwap，main180s/audit10s、输出512KiB；本轮science1200一次包括准备/整理/推送，audit10一次，总science98720<100000、audit31990<32000。原各科学计数/caps和旧rootledger不改。原件/模型/raw/error0删，完全新小输出须Git源码结果推送后RAM Release全byte/memberSHA和restoreindex读回，最终receipt再push；固定transport180s，root1200s从严，不自动下一项。
