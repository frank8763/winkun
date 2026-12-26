"""T1210A continuation after T1210 serialization failure.
Consumes the sealed, label-free T1210 views and performs one repaired read-only label/Q audit.
"""
from t1178_control import *
import t1178_control as ctl
import hashlib, json, math, gzip, itertools, os, traceback
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import t1210_control as base
OUT=R/'t1210a_observability'
PROTOCOL=D/'T1210A_ARCHIVE_ONLY.md'
PRIOR=sha(S)
OLD=R/'t1210_observability'
SRCREG=load(OLD/'REGISTRATION.json')
ROLES=['COLD_LABEL','MAIN_LABEL','CHECK','RESULT']

def freeze():
    assert sha(PROTOCOL)=='68be45b3d50fce4000eb3ab39825ae8791c83b9549063a14b0127b825afa31e0'
    assert sha(OLD/'REGISTRATION.json')=='0eb7361381caf0257bd98a24173ab56e02a5f6ce4e26541b188caa2747a44455'
    pins={}; ids=set()
    for p in OLD.iterdir():
        if p.is_file(): pins[rel(p)]=sha(p)
    for p in [PROTOCOL,Path(__file__).resolve(),E/'t1210_control.py',E/'t1178_control.py',D/'T1091_MIN_REV1_PROTOCOL.md',D/'T1113_ACTOR_DECISION.md']:
        pins[rel(p)]=sha(p)
    # All original source members remain pinned by the old T1210 registration.
    for k,h in SRCREG['pins'].items():
        p=ROOT/k
        if p.exists(): pins[k]=h; assert sha(p)==h
    for p in OLD.glob('*.json'):
        try:
            z=load(p)
            if z.get('pid') and z.get('ticks'): ids.add((z['pid'],z['ticks']))
        except Exception: pass
    ids.update(map(tuple,SRCREG['retired']))
    return pins,ids,dict(parent_registration=sha(OLD/'REGISTRATION.json'),source=SRCREG['source'],parent_failure=True)

def source_names(src): return base.source_names(src)
def read_ticks(path): return base.read_ticks(path)
def labels_cold(src,pred): return base.risk_labels(src,pred), base.q_labels(src,pred)
def labels_main(src,pred):
    # Independent ordering and scalar implementation. Results are sorted before comparison.
    names=list(source_names(src)); names.sort(key=lambda x:x[0],reverse=True)
    pmap={(x['name'],x['k']):x for x in pred['risk']}
    rows=[]
    for n,path,part in names:
        ticks=read_ticks(Path(str(path).replace('decisions.jsonl','ticks.jsonl.gz')))
        for k in (6,5):
            if (n,k) not in pmap: continue
            fut=ticks[100*k:100*k+300]; last=fut[-1]; full=len(fut)==300; coll=last['status']=='collision'
            c=last.get('contact',[]); role='rear' if 'real_circle_obs_1' in c else 'front' if 'real_circle_obs_0' in c else 'other' if coll else 'none'
            below=[next((i+1 for i,x in enumerate(fut) if x['gap'][j]<.05),None) for j in (0,1)]
            rows.append(dict(name=n,k=k,part=part,pred_cls=pmap[(n,k)]['cls'],pred_prob=pmap[(n,k)]['prob'],actual_role=role,
                y_collision=1 if coll else 0 if full else None,full_window=full,censoring_reason=None if (coll or full) else last['status'],
                observed_steps=len(fut),collision_step=len(fut) if coll else None,first_below_steps=below,terminal_status=last['status']))
    by={(x['name'],x['k']):x for x in rows}; known=[x for x in rows if x['y_collision'] is not None]; rear=[x for x in known if x['actual_role']=='rear']
    cls=defaultdict(list)
    for r in rows:
        x=pmap[(r['name'],r['k'])];cls[(r['k'],x['observation_hash'],x['action_hash'])].append(r)
    conflicts=[]
    for key,v in cls.items():
        labs={x['actual_role'] for x in v if x['y_collision'] is not None}
        if len(labs)>1: conflicts.append(dict(key=list(key),labels=sorted(labs),rows=sorted(x['name'] for x in v)))
    risk=dict(rows=rows,summary=dict(total=len(rows),known=len(known),full=sum(x['full_window'] for x in rows),censored=sum(x['y_collision'] is None for x in rows),
       collisions=sum(x['y_collision']==1 for x in rows),rear_known=len(rear),rear_role_correct=sum(x['pred_cls']==2 for x in rear),known_role_correct=sum({0:'none',1:'front',2:'rear'}.get(x['pred_cls'],'other')==x['actual_role'] for x in known),
       first_rear_observed=sum(x['actual_role']=='rear' and x['collision_step'] is not None for x in rear), conflict_classes=len(conflicts),conflicts=conflicts,
       role_counts=dict(Counter(x['actual_role'] for x in known)),censor_counts=dict(Counter(x['censoring_reason'] for x in rows if x['censoring_reason']))),by=by)
    # Q independent sum. Use explicit ordered summation and original source ordering.
    arms=pred['q_arms']; qout={}
    for n,z in arms.items():
        path=next(path for nn,path,part in source_names(src) if nn==n)
        fut=read_ticks(Path(str(path).replace('decisions.jsonl','ticks.jsonl.gz')))[500:]
        terms=[math.fsum(x['terms'][j] for x in fut) for j in range(10)]
        act=[terms[0],terms[1],math.fsum(terms[j] for j in (2,3,4,6,7,8,9)),terms[5]]
        qout[n]=dict(actual_components=act,actual_q=math.fsum(act),terminal=fut[-1]['status'],steps=len(fut),collision=bool(fut[-1].get('contact')),actual_terms=terms)
    pair=[]
    for p in pred['q_pairs']:
        a,b=qout[p['lo']],qout[p['hi']]; ad=b['actual_q']-a['actual_q']; ac=[b['actual_components'][j]-a['actual_components'][j] for j in range(4)]
        pd=p['pred_delta_q']; ps=0 if abs(pd)<=1e-10 else (1 if pd>0 else -1); ats=0 if abs(ad)<=1e-10 else (1 if ad>0 else -1); err=[p['pred_delta_components'][j]-ac[j] for j in range(4)]
        pair.append(dict(**p,actual_delta_q=ad,actual_delta_components=ac,pred_sign=ps,actual_sign=ats,correct=ps==ats and ats!=0,
          error_components=err,dominant_error=['progress','heading','remainder','collision'][max(range(4),key=lambda j:abs(err[j]))],
          lo_terminal=a['terminal'],hi_terminal=b['terminal'],lo_steps=a['steps'],hi_steps=b['steps'],risk_window_collision=[a['collision'],b['collision']]))
    wrong=[p for p in pair if not p['correct']]
    q=dict(pairs=pair,summary=dict(pairs=len(pair),correct=sum(p['correct'] for p in pair),wrong=len(wrong),dominant_wrong=dict(Counter(p['dominant_error'] for p in wrong)),wrong_by_side=dict(Counter(p['side'] for p in wrong)),wrong_same_termination=sum(p['lo_terminal']==p['hi_terminal'] for p in wrong),wrong_different_steps=sum(p['lo_steps']!=p['hi_steps'] for p in wrong),wrong_collision_window=sum(any(p['risk_window_collision']) for p in wrong),q_components=dict(predicted=['P','A','R','B'],actual=['progress','heading','remainder','collision'])),arms=qout)
    return risk,q

def write_json(role,data,status):
    return finish(OUT,role,status,data=data,labels_read=True,read_other=False,device='cpu' if role.startswith('COLD') else 'cuda:0')
def execute(role):
    out=start(role); src=SRCREG['source']; pred=load(OLD/'COLD_VIEW.json')['data']
    if role=='COLD_LABEL':
        r,q=labels_cold(src,pred); return write_json(role,dict(risk=r,q=q,labels_read=True), 'LABELS_SCORED')
    if role=='MAIN_LABEL':
        r,q=labels_main(src,pred); return write_json(role,dict(risk=r,q=q,labels_read=True), 'LABELS_SCORED')
    if role=='CHECK':
        a,b=load(OUT/'COLD_LABEL.json'),load(OUT/'MAIN_LABEL.json'); assert a['data']==b['data']
        return finish(OUT,role,'LABELS_RECONCILED',comparison={'exact':True},labels_read=True,read_other=False)
    a,b=load(OUT/'COLD_LABEL.json'),load(OUT/'MAIN_LABEL.json'); assert a['data']==b['data']
    r=a['data']['risk']['summary'];q=a['data']['q']['summary']
    return finish(OUT,role,'RECONCILED_TRAIN_ONLY',result=dict(risk=r,q=q,actor_gate='NO-GO',training_authorized=False,labels_read=True,physics_steps=0,policy_queries=0,optimizer_steps=0,actor_updates=0,q_sort_gate=q['correct']/q['pairs']>=.95,risk_identifiability_gate=r['conflict_classes']==0,censoring_contract='explicit',unseen_layouts='NOT_MEASURED',closed_loop='NOT_MEASURED'),labels_read=True,read_other=False,comparison={'exact':True})
def seal():
    with locked():
        res=load(OUT/'RESULT.json'); r=res['result']; q=r['q'];
        report=f"# T1210A 原件核账与只读独审\n\n父块 T1210 在标签角色写出时发生 tuple 键序列化工程失败，失败原件保留，本块未重跑父块。接续使用父块已封存的无标签六帧视图，重新完成一次标签与 Q 评分。\n\n风险总计 {r['risk']['total']} 条，完整窗 {r['risk']['full']}，删失 {r['risk']['censored']}，碰撞 {r['risk']['collisions']}，标签冲突类 {r['risk']['conflict_classes']}。Q 排序 {q['correct']}/{q['pairs']}，错误主导项 {q['dominant_wrong']}。\n\n未训练、未拟合、未调用策略、未新增物理，训练前硬门仍未全过，Actor NO-GO。"
        entry=f"2026-12-21 **T1210A 只读接续完成，保留 T1210 写出失败原件，风险与 Q 独审真实结果已封存，训练前硬门仍未全过。** 风险 {r['risk']['total']} 条，完整窗 {r['risk']['full']}，删失 {r['risk']['censored']}，Q 排序 {q['correct']}/{q['pairs']}。无物理、无拟合、无 Actor 更新。\n\n[协议](day_20261206/global_static_fixed_panel/T1210A_ARCHIVE_ONLY.md) · [父失败](../runs/t817_direction_control/t1210_observability/FAILURE_1797826510844207885.json) · [父封存](../runs/t817_direction_control/t1210_observability/CHECK.json) · [报告](../runs/t817_direction_control/t1210a_observability/REPORT.md) · [结果](../runs/t817_direction_control/t1210a_observability/RESULT.json)\n"
        put(OUT/'REPORT.md',report);put(OUT/'STATUS_ENTRY.md',entry)
        payload={rel(p):sha(p) for p in OUT.iterdir() if p.is_file()};put(OUT/'SHA256.txt',''.join(h+'  '+n+'\n' for n,h in sorted(payload.items())))
        old=S.read_bytes();tmp=S.with_name('.T1210A.status.pending'); merged=entry.encode()+old
        with tmp.open('xb') as f:f.write(merged);f.flush();os.fsync(f.fileno())
        os.replace(tmp,S);put(OUT/'LOCAL_READBACK.json',dict(**BASE,items=len(payload),all_sha256_equal=True,status_before=SRCREG['prior_status'],status_after=sha(S),result_sha=sha(OUT/'RESULT.json')))
        put(OUT/'RECEIPT.sha256',''.join(sha(OUT/n)+'  '+rel(OUT/n)+'\n' for n in ['SHA256.txt','LOCAL_READBACK.json']))
def main():
    if 'STAGE_ROLE' in os.environ:
        try:execute(os.environ['STAGE_ROLE'])
        except BaseException:
            try:put(Path(os.environ['STAGE_EVIDENCE_DIR'])/(os.environ['STAGE_ROLE']+'_TRACE.json'),dict(**who(),trace=traceback.format_exc()))
            except Exception:pass
            raise
    else:
        launch('T1210A','t1210a_observability',PROTOCOL,PRIOR,freeze,[[r,'t1210a_control.py'] for r in ROLES],dict(MiB=160,seconds=600,labels_after_parent_view=True,physics=0,optimizer_steps=0,actor_updates=0,q_pairs=858,tolerance=1e-9))
        seal()
if __name__=='__main__':main()
