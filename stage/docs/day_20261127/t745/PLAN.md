# T745 已有完整轨迹上的支持覆盖与行为变化定位

用户2026-11-27要求下一步开始。T743固定容量旧403/source7全保、开发174净增5；T744三布局72起点净增0。本项在不改变任何policy或重新仿真的条件下，分辨“扩大的局部修正没有覆盖实际历史”和“覆盖且改变动作但没有改善终局”。

完整比较174+72=246对已审计历史，原compact和候选各一条，不抽选成功或失败子集。逐ID比较实际保存的动作/状态/nativecounts/位置/均值/owncarry/积分数组，按相同累计native时间对齐，不假设两条轨迹索引始终等时。所有初态/scene/goal必须相同。

只从两个immutable checkpoint读取tensor，不实例化Actor、不运行GRU或完整神经forward；已保存h_after由下一步hidden_before及末last_hidden_after重建，normalized观测按原mean/scale/clamp得到184特征。完整owncarry有效性复用原独立审计；本项不重复声称新carry重演。投影采用原逐行184元素规约，kernel/rowwise matvec按部署算术，分析两个局部readout在各自实访历史的非零响应/新增响应/差值。存在响应不自动是正确恢复标签，无新teacher/回报推断。

固定零响应/差值1e-12诊断门槛、逐ID与gain7/loss2/unchangedfailure分组均报告。合成投影batch1合同与NumPy距离/basis交叉检验每条真实历史首点；检查两模型除radii/weights外全部tensor精确相同、总2779660B。

独立最多600秒science，0Actor/Value/optimizer/gradient/native/cmd/transport；output8MiB/global9.75GiB含128MiB余量/10GiB硬限/free40GiB、CPU15单线程100%/Nice19/RAM8GiB/noSwap。旧所有root/helper/worker/driver/finalizer强guard真退后唯一launch，writer lock，完整inputSHA入口/出口、逐rowinputstats，entry/exit outside global scan。Phase仅resource metadata，冲突只本Stage等待不动别人/不延deadline。保留全部旧FAILED/raw/models与T698，remoteDEFERRED。

本诊断沿用T558已有支持覆盖分析思想，但当前完整循环carry/8D函数与全部246对未作过本分析；不是算法新颖性。只一次诊断，不自动启动新学习或native，不从失败中选更好seed/半径。完成后按实际覆盖与行为证据提出一个可证伪机制，任何新学习/native另行完整预算和授权。
