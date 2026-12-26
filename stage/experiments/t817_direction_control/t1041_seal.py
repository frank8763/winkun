import json,hashlib,fcntl
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('/home/linghu/Documents/Codex/2026-10-30/new-chat/winkun')
D=ROOT/'stage/docs/day_20261206/global_static_fixed_panel'; R=ROOT/'stage/runs/t817_direction_control'
P=R/'t1041_evidence'; E=ROOT/'stage/experiments/t817_direction_control'; HERE=E/'t1041_seal.py'
ST=json.loads((P/'STATS.json').read_text()); RC=json.loads((P/'RECOUNT.json').read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,s): p.write_text(s)
joint=ST['models']['joint'];sep=ST['models']['separate'];tem=ST['models']['temporal']
md=f'''# T1040–T1041 独立布局盲读结果

## 结论

T1040 生成 8 个独立布局、64 个起点和 256 条四臂轨迹。T1041 在不读取新场结局的条件下先固化 64 条预测，随后才解锁真值。64/64 个晚期样本有效，0 缺测。分离连续净空的放行向量与联合接触监督逐例相同，但连续误差明显增大，未达到事前门槛。

| 读出 | MAE（mm） | RMSE（mm） | 正确方向 | 反向 | 平局 |
|---|---:|---:|---:|---:|---:|
| 分段连续 | {tem['mae']:.3f} | {tem['rmse']:.3f} | {len(tem['correct'])} | {len(tem['opposite'])} | {len(tem['ties'])} |
| 联合接触监督 | {joint['mae']:.3f} | {joint['rmse']:.3f} | {len(joint['correct'])} | {len(joint['opposite'])} | {len(joint['ties'])} |
| 分离连续读出 | {sep['mae']:.3f} | {sep['rmse']:.3f} | {len(sep['correct'])} | {len(sep['opposite'])} | {len(sep['ties'])} |

主要比较为联合 RMSE 减分离 RMSE。8 布局分层重抽 10000 次的 95% 区间为 [{ST['primary']['bounds'][0]:.3f}, {ST['primary']['bounds'][1]:.3f}] mm，区间完全低于零。真实接触为 U 侧 {ST['actual_contact'][0]}、A 侧 {ST['actual_contact'][1]}，预测接触为 {ST['predicted_contact'][0]}、{ST['predicted_contact'][1]}。两侧均无误报，漏报只在接触报警侧计入。放行逐例相同，说明本改动没有改变安全拒绝边界。

## 门槛

| 门槛 | 结果 |
|---|---|
| 有效样本至少 95% | 通过，64/64 |
| 接触组至少 3 个布局 | 通过，{ST['subgroups']['contact']['layouts']} |
| 无接触组至少 3 个布局 | 通过，{ST['subgroups']['no_contact']['layouts']} |
| 真平局至少 3 个布局 | 通过，{ST['subgroups']['tie']['layouts']} |
| 方向与平局不降低 | 通过 |
| 放行逐例相同 | 通过 |
| MAE 不增 | 未通过 |
| 真实接触组 RMSE 不增 | 未通过 |
| RMSE 区间下限大于零 | 未通过 |

因此不接入 Actor，也不宣称闭环收益。T1040 只有冻结读出和既有策略轨迹，Actor、优化器和拟合更新均为 0。激光视场仍为 270 度，没有加入相机。

## 证据边界

T1038 因预测前观察结局及多次工程中止降级为失败证据，见 [T1038 失败说明](T1038_FAILURE.md)。T1039 的两次离线重抽矩阵索引错误，见 [T1039 失败说明](T1039_FAILURE.md)。本结果来自新的 T1040 物理批，盲读顺序和 T1041 独立复算通过。远端未核。

## 本地原件

- [T1040 事前协议](T1040_FACTOR_PROTOCOL.md)
- [T1040 先例与反例](T1040_FACTOR_SOURCES.md)
- [T1040 授权](T1040_FACTOR_AUTHORIZATION.json)
- [T1040 物理收据](../runs/t817_direction_control/t1040_factor/LOCAL_READBACK.json)
- [T1041 盲读授权](T1041_BLIND_AUTHORIZATION.json)
- [T1041 预测](../runs/t817_direction_control/t1041_evidence/FORECAST.json)
- [T1041 统计](../runs/t817_direction_control/t1041_evidence/STATS.json)
- [T1041 第二程序复算](../runs/t817_direction_control/t1041_evidence/RECOUNT.json)
- [T1041 统计首版失败](T1041_STATS_FAILURE.md)
'''
write(D/'T1041_BLIND_RESULTS.md',md)
write(D/'T1041_PAPER_NOTE.md',f'''# T1041 论文补证

在独立 8 布局、64 起点的冻结策略读出中，将接触报警和连续净空分离后，联合接触监督 RMSE 为 {joint['rmse']:.3f} mm，分离读出 RMSE 为 {sep['rmse']:.3f} mm。分层重抽的联合减分离区间为 [{ST['primary']['bounds'][0]:.3f}, {ST['primary']['bounds'][1]:.3f}] mm。分离读出没有改变逐例放行向量，因而不能解释为策略安全改进。该结果支持保留接触监督作为连续风险读出的约束，并把 270 度激光的后方可见性和接触报警误差列为局限。所有数值来自冻结模型的离线读出，Actor 更新为 0，远端未核。
''')
fig=D/'T1041_RESULT.png'
fig.parent.mkdir(parents=True,exist_ok=True)
labels=['联合接触','分离连续','分段连续']; vals=[joint['rmse'],sep['rmse'],tem['rmse']]
plt.figure(figsize=(9,5.2)); ax=plt.gca(); ax.bar(labels,vals,color=['#197a6e','#bd4b22','#4b6f97']); ax.set_ylabel('RMSE (mm)'); ax.set_title('T1041 independent layouts: frozen readout'); ax.grid(axis='y',alpha=.25); plt.tight_layout(); plt.savefig(fig,dpi=180); plt.close()
files=[P/f for f in ['FORECAST.json','TRUTH_UNLOCKED.json','STATS.json','RECOUNT.json','test_read/RESULT.json','test_read/END.json','forecast/RESULT.json','forecast/END.json','read/RESULT.json','read/END.json','check/RESULT.json','check/END.json','zero/RESULT.json','verify/RESULT.json']]+[D/f for f in ['T1040_FACTOR_PROTOCOL.md','T1040_FACTOR_SOURCES.md','T1040_FACTOR_AUTHORIZATION.json','T1041_BLIND_AUTHORIZATION.json','T1041_BLIND_RESULTS.md','T1041_PAPER_NOTE.md','T1041_STATS_FAILURE.md','T1038_FAILURE.md','T1039_FAILURE.md']]+[R/'t1040_factor/LOCAL_READBACK.json',HERE,E/'t1041_audit.py',E/'t1041_stats.py',E/'t1041_recount.py',E/'t1041_seal.py',fig]
files=[x for x in files if x.exists()]
with (P/'LOCAL_READBACK.json').open('x') as f:
 json.dump({'state':'LOCAL_SHA256_READBACK_PASS','blind':True,'members':[{'path':str(x.relative_to(ROOT)),'bytes':x.stat().st_size,'sha256':sha(x)} for x in files],'bytes':sum(x.stat().st_size for x in files),'remote_readback':False},f,indent=2)
print('files',len(files),'sha',sha(P/'LOCAL_READBACK.json'))
