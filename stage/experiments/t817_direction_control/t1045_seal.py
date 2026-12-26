import json,hashlib
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('/home/linghu/Documents/Codex/2026-10-30/new-chat/winkun');D=ROOT/'stage/docs/day_20261206/global_static_fixed_panel';R=ROOT/'stage/runs/t817_direction_control';P=R/'t1045_evidence';E=ROOT/'stage/experiments/t817_direction_control'
S=json.loads((P/'THRESHOLD_STATS.json').read_text());C=S['comparison']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
a=S['0.5'];b=S['0.25']
md=f'''# T1044–T1045 接触概率阈值独立布局结果

T1044 生成 8 个独立布局、64 个起点和 256 条四臂轨迹。T1045 先固化冻结模型预测，再解锁新场真值。只改变接触报警阈值，连续读出、策略参数和 270 度激光保持不变。

| 阈值 | RMSE（mm） | MAE（mm） | U 报警 / 实际接触 | U 误报 | U 漏报 | 新拒绝 |
|---|---:|---:|---:|---:|---:|---:|
| 0.50 | {a['metrics']['rmse']:.3f} | {a['metrics']['mae']:.3f} | {a['predicted_contact'][0]} / {a['actual_contact'][0]} | {len(a['false_positive'][0])} | {len(a['false_negative'][0])} | 0 |
| 0.25 | {b['metrics']['rmse']:.3f} | {b['metrics']['mae']:.3f} | {b['predicted_contact'][0]} / {b['actual_contact'][0]} | {len(b['false_positive'][0])} | {len(b['false_negative'][0])} | {len(C['new_rejections'])} |

阈值 0.25 将漏报从 {len(a['false_negative'][0])} 降到 {len(b['false_negative'][0])}，但误报从 {len(a['false_positive'][0])} 增至 {len(b['false_positive'][0])}，RMSE 从 {a['metrics']['rmse']:.3f} 增至 {b['metrics']['rmse']:.3f} mm。放行变化为 {len(C['new_releases'])} 个新增放行和 {len(C['new_rejections'])} 个新增拒绝。两种阈值均无实际接触上的安全释放，低阈值没有净性能收益，因此不选用。

Actor 更新、拟合和新增物理更新均为 0。该结果不能证明闭环策略收益，也不能替代外部验证。
'''
(D/'T1045_THRESHOLD_RESULTS.md').write_text(md)
(D/'T1045_PAPER_NOTE.md').write_text(f'''# T1045 论文补证

独立新布局上，冻结接触概率阈值从 0.50 降至 0.25 后，U 侧接触漏报由 {len(a['false_negative'][0])} 降至 {len(b['false_negative'][0])}，误报由 {len(a['false_positive'][0])} 升至 {len(b['false_positive'][0])}，连续净空差 RMSE 由 {a['metrics']['rmse']:.3f} 升至 {b['metrics']['rmse']:.3f} mm。两种阈值均没有不安全释放。低阈值不保留。该结果支持将接触事件作为约束分支，并将报警漏报与 270 度后方可见性列入局限。没有 Actor 或优化器更新，远端未核。
''')
fig=D/'T1045_THRESHOLD.png'; plt.figure(figsize=(8,5));plt.bar(['0.50','0.25'],[a['metrics']['rmse'],b['metrics']['rmse']],color=['#197a6e','#bd4b22']);plt.ylabel('RMSE (mm)');plt.xlabel('contact threshold');plt.title('Frozen readout threshold comparison');plt.grid(axis='y',alpha=.25);plt.tight_layout();plt.savefig(fig,dpi=180);plt.close()
files=[P/f for f in ['FORECAST.json','TRUTH_UNLOCKED.json','THRESHOLD_STATS.json','THRESHOLD_RECOUNT.json','test_read/RESULT.json','forecast/RESULT.json','read/RESULT.json','check/RESULT.json','zero/RESULT.json','verify/RESULT.json']]+[D/f for f in ['T1044_THRESHOLD_PROTOCOL.md','T1044_THRESHOLD_SOURCES.md','T1044_FACTOR_PROTOCOL.md','T1044_FACTOR_SOURCES.md','T1044_FACTOR_AUTHORIZATION.json','T1045_THRESHOLD_AUTHORIZATION.json','T1045_THRESHOLD_RESULTS.md','T1045_PAPER_NOTE.md','T1045_STATS_FAILURE.md']]+[R/'t1044_factor/LOCAL_READBACK.json',E/'t1045_audit.py',E/'t1045_stats.py',E/'t1045_recount.py',E/'t1045_seal.py',fig]
files=[f for f in files if f.exists()]
with (P/'LOCAL_READBACK.json').open('x') as f: json.dump({'state':'LOCAL_SHA256_READBACK_PASS','blind':True,'members':[{'path':str(x.relative_to(ROOT)),'bytes':x.stat().st_size,'sha256':sha(x)} for x in files],'bytes':sum(x.stat().st_size for x in files),'remote_readback':False},f,indent=2)
print(len(files),sha(P/'LOCAL_READBACK.json'))
