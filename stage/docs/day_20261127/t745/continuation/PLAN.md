# T745 仅未执行分析的工程续接

原root真实FAILED保留，原因在导入历史控制器后CPU从15变14；实测before[15]→after_import[14]→after_guard[14]→真实_affinity恢复[15]。失败发生于任何模型tensor读取、投影、局部readout和载荷分析前，0Actor/optimizer/native。历史guard脚本含导入期核绑定是唯一复现根因，不是科学方法失败。

本独立续接只在原绝对截止内接尚未开始的分析；源码唯一变动为在历史导入后用_real_affinity真绑定CPU15并保留原断言，及添加原失败root/unit/PID真退出检查。任务、模型、阈值、全246对、无forward/学习/native与600秒总预算均不变。不重启原root、不改原error/protocol/source；本次所有操作仍共享原absolute_stop。准备/失败/probe与续接计实际、总不超原600预留。
