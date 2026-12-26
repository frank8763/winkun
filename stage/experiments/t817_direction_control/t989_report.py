"""T989 post-audit reporting only. No candidate selection, refitting or sampling."""
from pathlib import Path
import math,fcntl,re
from t989_trial import s,src,t,fixed,base,E,R,D,OUT,AUTH,FILES,read,write,m
import t988_report as origin
REPORT=R/'t989_report'
TARGET=D/'T989_CLEARANCE_RESULTS.md'
NAMES=dict(zero='零差',pooled='二维统一斜率',history='风险差 · 有序',absolute='绝对风险 · 有序',
           clearance='连续净空 · 有序',current='连续净空 · 当前',shuffle='连续净空 · 置乱')
def dr(v):
    d=v['direction']
    return '%d/%d'%(d['correct'],d['n']) if d['n'] else '—'

def describe(a,b):
    raw=read(src.OUT/'score/RESULT.json')
    groups=raw['analysis']['table'];rows=raw['rows']
    assert b['order']==[[v['key'],v['time'],v['side'],axis] for v in groups for axis in m.AXES if v[axis]]
    count=len(b['order'])
    stats={};detail=[]
    for j,(key,time,side,axis) in enumerate(b['order']):
        v=groups[int(key[1:])][axis]
        u,w=rows[v['first']:v['first']+2]
        assert u['key']==w['key']==key and u['axis']==w['axis']==axis
        assert u['action'][m.AXES.index(axis)]<w['action'][m.AXES.index(axis)]
        pair=[z['cost'] for z in (u,w)]
        assert pair==v['cost']
        change=pair[0]-pair[1]
        gap=[min(1.,max(0.,z['future_min'])) for z in (u,w)]
        assert [min(1.,max(0.,1.-g/.1)) for g in gap]==pair
        flip=u['clear']!=w['clear']
        detail.append(dict(key=key,axis=axis,gap=gap,risk=pair,delta=change,flip=flip,first_safe=u['clear']))
    for i,name in enumerate(m.ARMS):
        preds=b['prediction'][i]
        assert len(preds)==count
        errors=[];wrong=[];flips=[];right_flips=[];ties=[];false_equal=[]
        active=[];direction=[];endpoint=[];gap_error=[]
        for j,(p,row) in enumerate(zip(preds,detail,strict=True)):
            d=row['delta']
            label=row['key']+'_'+row['axis']
            if name in m.MODELS:
                raw_pred=b['raw_endpoints'][i-2][j]
                vals=raw_pred
                if name in m.GAP_MODELS:
                    vals=[min(1.,max(0.,1.-g/.1)) for g in raw_pred]
                    gap_error.extend(abs(x-y) for x,y in zip(raw_pred,row['gap']))
                assert vals==b['endpoints'][i-2][j] and p==vals[0]-vals[1]
                endpoint.extend((x-y)**2 for x,y in zip(vals,row['risk']))
            errors.append((p-d)**2)
            if abs(d)>=.01:
                active.append(label)
                if abs(p)<=1e-12:ties.append(label)
                elif d*p>0:direction.append(label)
                else:wrong.append(label)
            if row['flip']:
                flips.append(label)
                if abs(p)>1e-12 and ((p<0)==row['first_safe']):right_flips.append(label)
        q=a['metrics'][name]
        assert q['direction']==dict(correct=len(direction),n=len(active),tied=len(ties))
        assert math.isclose(q['rmse'],math.sqrt(math.fsum(errors)/count),abs_tol=1e-12)
        stats[name]=dict(risk_change_rmse=q['rmse'],active=len(active),ties=ties,opposite=wrong,
          flips=flips,correct_flips=right_flips,flip_roots=len({k.split('_')[0] for k in flips}),
          gap_mae_mm=(1000*math.fsum(gap_error)/len(gap_error) if gap_error else None),
          endpoint_risk_rmse=(math.sqrt(math.fsum(endpoint)/len(endpoint)) if endpoint else None))
    return dict(descriptive_only=True,metrics=stats,source_sha=fixed.sha(OUT/'estimate/RESULT.json'),
                original=detail,actor_updates=0,physical=0)

def render(a,summary):
    cover=a['coverage'];q=a['metrics']['clearance']
    decision='通过预测条件，仍需单独登记真实闭环' if a['passed'] else '未通过预测条件，停止本轮真实策略训练'
    lines=['# T989　先预测连续最低净空，能否更准确地比较两个动作？','',
        '2026-12-15。**'+decision+'。** GPU 或 CPU 主算的逐值结果已由独立 CPU 进程复核。所有辅助模型仅使用策略编码器和记忆的副本。','',
        '按全部 96 个起点分六折，同一起点的两个维度和四个动作不跨折。共 %d 个起点有分支、%d/192 对实测动作，无机会编号为 %s。未触发保留在抽样框中，不虚构代价。表内所有误差按同一风险差计算。方向分母只取实测差绝对值至少 0.01 的动作对，平局计入分母且不算正确。'%(cover['observed_roots'],cover['observed_pairs'],'、'.join('L%02d'%k for k in cover['missing_opportunity_ids']) or '无'),'',
        '|监督或对照|风险差 RMSE|方向正确|有效差中预测平局|前紧|后紧|驱动|转向|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for k,name in NAMES.items():
        v=a['metrics'][k]
        lines.append('|%s|%.5f|%s|%d|%s|'%(name,v['rmse'],dr(v),v['direction']['tied'],'|'.join(dr(v['by'][j]) for j in ('front','rear','drive','steer'))))
    lines+=['','有序净空相对零差、相对有序风险差的均方误差增量 95%% 区间依次为 [%+.5f, %+.5f]、[%+.5f, %+.5f]。按四层分别整起点抽取 24 个，重抽 10,000 次。区间只反映固定折外预测的样本变异。'%(*q['mse_change_vs_zero'],*q['mse_change_vs_history']),'',
        '有序净空与绝对风险组都用两端绝对误差平方的平均，二者主要区别为监督的物理量与固定读出。与风险差组比较时，是否学习两动作的共同偏差也会改变。','']
    names=dict(error='低于零差 RMSE 的九成',mse_ci_zero='相对零差的区间上限小于零',mse_ci_history='相对有序风险差的区间上限小于零')
    for k in ['pooled','history','absolute','current','shuffle']:names['beats_'+k]='低于'+NAMES[k]+'的 RMSE'
    for k,label in [('front','前紧'),('rear','后紧'),('drive','驱动'),('steer','转向')]:
        names[k+'_direction']=label+'至少 8 个有效差且方向正确率达到 75%'
        names[k+'_stable']=label+' RMSE 不高于零差'
    assert names.keys()==a['gate'].keys()
    for ok,title in ((False,'未满足'),(True,'满足')):
        lines+=['**'+title+'**　'+('、'.join(names[k] for k,v in a['gate'].items() if v==ok) or '无')+'。','']
    g=summary['metrics']['clearance']
    lines+=['## 事后描述与复核','',
        '两条分支仅有一条安全到达的 %d 对来自 %d 个起点。以下只用于解释，未根据这些统计重选候选。净空绝对误差在映射前按动作逐端计算。'% (len(g['flips']),g['flip_roots']),'',
        '|监督或对照|安全翻转对判对数|净空平均绝对误差（mm）|','|---|---:|---:|']
    for k,name in NAMES.items():
        v=summary['metrics'][k]
        lines.append('|%s|%d/%d|%s|'%(name,len(v['correct_flips']),len(v['flips']),'—' if v['gap_mae_mm'] is None else '%.2f'%v['gap_mae_mm']))
    lines+=['','主算使用 %s，共 30 个辅助模型各 64 步，1,920 次辅助更新和 6 次线性求解。CPU 从无损原件重取标签，用 GRUCell、显式 Adam 和 Cholesky 重建后丢弃。复核 %d 个折外差值、映射前后预测端值、逐步损失和 220,830 个终值参数，最大绝对误差 %.3g，方向与判定一致。无新增物理、策略更新或工程缺测。远端未核。'%(a['resource'].get('device','CPU'),a['comparison']['predictions'],a['comparison']['maximum']),'',
        '[协议](T989_CLEARANCE_PROTOCOL.md) · [来源](T989_CLEARANCE_SOURCES.md) · [设计散列](T989_CLEARANCE_DESIGN_SHA256.txt) · [登记](T989_CLEARANCE_AUTHORIZATION.json) · [同起点原始干预](T988_AXES_RESULTS.md) · [折外值](../../../runs/t817_direction_control/t989_clearance/estimate/RESULT.json) · [独审](../../../runs/t817_direction_control/t989_clearance/audit/RESULT.json) · [标量重算](../../../runs/t817_direction_control/t989_report/DESCRIPTION.json) · [原件收据](../../../runs/t817_direction_control/t989_clearance/LOCAL_READBACK.json) · [报告收据](../../../runs/t817_direction_control/t989_report/LOCAL_READBACK.json)']
    return '\n'.join(lines)+'\n'

def report():
    assert not REPORT.exists() and not TARGET.exists() and not s.cal.resource()['overlap']
    origin.locked()
    s.leases.verify_inputs(read(AUTH))
    for folder in [src.OUT,src.REPORT,OUT]:t.check_receipt(folder/'LOCAL_READBACK.json')
    assert not list(OUT.rglob('FAIL*'))
    assert len(list(OUT.rglob('START.json')))==2
    for f in OUT.rglob('START.json'):
        v=read(f)
        assert v['auth']==fixed.sha(AUTH) and fixed.base.service.startticks(v['pid'])!=v['ticks']
    a=read(OUT/'audit/RESULT.json');b=read(OUT/'estimate/RESULT.json')
    assert a['sha']==fixed.sha(OUT/'estimate/RESULT.json') and a['metrics']==b['metrics'] and a['gate']==b['gate']
    assert a['passed']==b['passed']==all(a['gate'].values()) and not a['actor_updates']
    assert a['comparison']['maximum']<=1e-7
    detail=describe(a,b);body=render(a,detail)
    REPORT.mkdir();write(REPORT/'DESCRIPTION.json',detail)
    with TARGET.open('x') as f:f.write(body)
    files={*FILES,Path(__file__).resolve(),TARGET,AUTH,OUT/'LOCAL_READBACK.json',OUT/'audit/RESULT.json',OUT/'estimate/RESULT.json',origin.DOC,origin.FROZEN,REPORT/'DESCRIPTION.json',src.REPORT/'LOCAL_READBACK.json'}
    for item in re.findall(r'\]\(([^)]+)\)',body):
        dest=(D/item).resolve()
        if dest!=REPORT/'LOCAL_READBACK.json':assert dest.is_file() and dest in files,dest
    assert sum(f.stat().st_size for f in files)<32*2**20
    t.receipt(sorted(files),REPORT/'LOCAL_READBACK.json');print(body)
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        report()
