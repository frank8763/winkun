from t1178_control import *
import json
out=R/'t1201_motion_preflight'
reg=load(out/'REGISTRATION.json'); result=load(out/'RESULT.json')
report='''# T1201 六帧几何残差风险头预检\n\n预检通过仅证明输入合同、两路可见历史重建和严动作支持检查可执行。没有读取未来标签，没有拟合风险头、Q 或 Actor，没有优化器步和物理步。风险、Q 和 Actor 仍需后续独立门。\n\n两路输出 4266 个 TRAIN 及固定格点窗口，最大独审差不超过 1e-9，严半径支持检查通过。T1200/T1200-S 原失败原件保持只读。\n'''
entry='''2026-12-20 T1201 只读预检通过。六帧可见历史和当拍动作输入合同、两路独立几何重建、单位/时间/分区和动作支持均通过。标签仍未读取，风险头、Q、Actor 均未拟合，训练仍 NO-GO。'''
seal(out,report,entry,sha(out/'REGISTRATION.json'),sha(out/'RESULT.json'))
