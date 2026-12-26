"""Create a reproducible summary from already fitted and independently checked predictions."""
import fcntl
from pathlib import Path
from t986_trial import s,src,m,read,write,t,fixed,base,E,R,D,OUT,AUTH,FILES
TARGET=D/'T986_MEMORY_RESULTS.md'
REPORT=R/'t986_report'
NAMES=dict(zero='零差',pooled='统一斜率',current='当前包',history='有序历史',shuffle='置乱早期激光',extrema='逐束极值',absolute='有序绝对监督')

def fmt(v):
    return '—' if v is None else f'{v:.5f}'
def direction(q):
    d=q['direction'];return str(d['correct'])+'/'+str(d['n']) if d['n'] else '—'

def render(actor):
    assert actor['state']=='AUDIT_PASS'
    metrics=actor['metrics'];h=metrics['history']
    result='达到预定预测条件，须另行登记闭环试点' if actor['passed'] else '未达到预定预测条件，不接入真实策略训练'
    lines=['# T986　历史记忆能否预判一拍动作造成的风险差','',
           '2026 年 12 月 15 日。独立 CPU 复算通过。**'+result+'。** 原始 Actor 冻结。下列网络使用编码和记忆的副本，只为预测风险训练，未更新部署策略。','',
           '## 1　同一批动作对的六折留出结果','',
           '共 %d 对，来自 96 个训练专用起点，同一起点早晚动作对在同一折。每个实际动作对同权，未按结果挑选。未来代价从分岔帧开始计算。方向分母只取实测峰值代价差绝对值至少 0.01 的动作对，平局不算正确。零差模型所有方向均平局。'%(h['n']),'',
           '|方法|全部 RMSE|方向正确|前紧方向|后紧方向|后紧晚期方向|相对零差的均方误差差值 95% 区间|',
           '|---|---:|---:|---:|---:|---:|---:|']
    for name,v in metrics.items():
        by=v['by']
        lines.append('|'+NAMES[name]+'|'+fmt(v['rmse'])+'|'+direction(v)+'|'+
          '|'.join(direction(by[x]) for x in ('front','rear','late_rear'))+'|[%+.5f, %+.5f]|'%tuple(v['mse_change_vs_zero']))
    lines+=['','|方法|前紧早期 RMSE|前紧晚期 RMSE|后紧早期 RMSE|后紧晚期 RMSE|','|---|---:|---:|---:|---:|']
    for name,v in metrics.items():
        lines.append('|'+NAMES[name]+'|'+'|'.join(fmt(v['by'][b]['rmse']) for b in ('early_front','late_front','early_rear','late_rear'))+'|')
    labels=dict(error='总体 RMSE 低于零差的九成',mse_ci='相对零差的均方误差差值区间上限小于零',
        beats_pooled='优于统一斜率',beats_current='优于当前包',beats_shuffle='优于置乱',beats_extrema='优于极值')
    for g,l in [('front','前紧'),('rear','后紧'),('late_rear','后紧晚期')]:
        labels[g+'_direction']=l+'至少 8 对且方向正确率达到 75%'
        labels[g+'_stable']=l+' RMSE 不高于零差'
    lines+=['','## 2　预定条件与解释','']
    for ok,title in ((False,'未满足'),(True,'满足')):
        lines.append('**'+title+'**　'+('、'.join(labels[k] for k,v in actor['gate'].items() if v==ok) or '无')+'。')
        lines.append('')
    lines+=['重采样保留同一起点的两时刻及全部模型，按前后层各抽 48 个起点，共 10,000 次。区间固定折外输出，未包含重训随机性。低于零差只说明可以估计部分风险差。判断收益是否依赖有序历史，还须同时比较当前包、置乱与极值。置乱也可能破坏车况与回波的一致性。含动作绝对监督只作同架构对照，不事后改选模型。','',
        '## 3　逐值复核','',
        '主进程使用%s。独立 CPU 进程从无损原件重建标签，逐个 GRUCell、手工 Adam 递推和 Cholesky 求解。主进程 30 个辅助模型各 64 步，合计 1,920 步及 6 次线性求解。复算同预算并丢弃。共核对 %s 个折外差值、全部端值、1,920 个损失与 220,830 个终值参数，最大绝对误差 %.3g，限值 1e−7，方向及判定一致。0 新物理、0 Actor 更新、0 缺测。本地逐件 SHA-256 读回，远端未核。'%(actor['resource'].get('device','CPU'),actor['comparison']['predictions'],actor['comparison']['maximum']),'',
        '[方法](T986_MEMORY_PROTOCOL.md) · [来源](T986_MEMORY_SOURCES.md) · [登记](T986_MEMORY_AUTHORIZATION.json) · [早晚干预](T985_VISIBILITY_RESULTS.md) · [折外值](../../../runs/t817_direction_control/t986_memory/estimate/RESULT.json) · [独审](../../../runs/t817_direction_control/t986_memory/audit/RESULT.json) · [原件收据](../../../runs/t817_direction_control/t986_memory/LOCAL_READBACK.json) · [报告收据](../../../runs/t817_direction_control/t986_report/LOCAL_READBACK.json)']
    return '\n'.join(lines)+'\n'

def report():
    assert not REPORT.exists() and not TARGET.exists() and not s.cal.resource()['overlap']
    s.leases.verify_inputs(read(AUTH));t.check_receipt(OUT/'LOCAL_READBACK.json')
    assert not list(OUT.rglob('FAIL*'))
    for f in OUT.rglob('START.json'):
        v=read(f)
        assert v['auth']==fixed.sha(AUTH) and fixed.base.service.startticks(v['pid'])!=v['ticks']
    a=read(OUT/'audit/RESULT.json');b=read(OUT/'estimate/RESULT.json')
    assert a['sha']==fixed.sha(OUT/'estimate/RESULT.json') and a['metrics']==b['metrics'] and a['gate']==b['gate']
    assert a['passed']==b['passed']==all(a['gate'].values()) and not a['actor_updates']
    assert a['comparison']['maximum']<=1e-7
    text=render(a)
    REPORT.mkdir()
    with TARGET.open('x') as f:f.write(text)
    files=[*FILES,Path(__file__).resolve(),TARGET,AUTH,OUT/'LOCAL_READBACK.json',OUT/'audit/RESULT.json',OUT/'estimate/RESULT.json',D/'T985_VISIBILITY_RESULTS.md']
    t.receipt(files,REPORT/'LOCAL_READBACK.json');print(text)

if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        report()
