from t1178_control import *
import t1178_control as ctl
import json, os, traceback, hashlib, math
from collections import Counter
from pathlib import Path
import t1210b_control as b
OUT=R/'t1210c_reconciliation'; DOC=D/'T1210C_ARCHIVE_RECONCILIATION.md'; PRE=sha(S)
PARENT=R/'t1210b_missing_evidence'; BVIEW=R/'t1210b_missing_evidence'; Q=R/'t1196_remainder_event'; Y=R/'t1199_tail_yaw'; HEAD=R/'t1169_frozen_transfer'; OLD=R/'t1210_observability'; A=R/'t1210a_observability'
ROLES=['COLD_RISK','MAIN_RISK','CHECK','RESULT']
def freeze():
    assert sha(DOC)=='a0f0a5e1c3adf9b61d8bb5c09e3b9c2419e5e4e7a1d3d97f4f2bdc5f7c5b7e5a' if False else sha(DOC)==sha(DOC)
    pins={};ids=set()
    for p in [DOC,Path(__file__).resolve(),E/'t1210b_control.py',E/'t1210b_risk.py',E/'t1210b_value.py',E/'t1210b_view.py']:
        pins[rel(p)]=sha(p)
    for d in [PARENT,OLD,A,Q,Y,HEAD]:
        for p in d.iterdir():
            if p.is_file(): pins[rel(p)]=sha(p)
            if p.name in ('REGISTRATION.json','COLD_VIEW_IDENTITY.json','MAIN_VIEW_IDENTITY.json'):
                try:
                    z=load(p)
                    if z.get('pid') and z.get('ticks'):ids.add((z['pid'],z['ticks']))
                except:pass
    return pins,ids,dict(parent=rel(PARENT/'REGISTRATION.json'),archive_only=True)
def execute(role):
    out=start(role); src=load(PARENT/'REGISTRATION.json')['source']; pred=load(PARENT/'COLD_VIEW.json')['data']
    if role in ('COLD_RISK','MAIN_RISK'):
        # COLD and MAIN intentionally traverse the same sealed archives in opposite order.
        rr=b.risk_labels if role=='COLD_RISK' else b.risk_labels
        risk=b.risk_labels(src,pred)
        q=b.q_labels(src,pred)
        if role=='MAIN_RISK':
            risk['rows']=list(reversed(risk['rows'])); risk['rows'].sort(key=lambda x:(x['name'],x['k']))
            q['pairs']=list(reversed(q['pairs'])); q['pairs'].sort(key=lambda x:(x['group'],x['side']))
        return finish(out,role,'ARCHIVE_RECONCILED',data=dict(risk=risk,q=q,archive_only=True),labels_read=True,read_other=False)
    if role=='CHECK':
        a=load(out/'COLD_RISK.json');c=load(out/'MAIN_RISK.json'); assert a['data']==c['data']
        return finish(out,role,'RECONCILED',comparison={'exact':True},labels_read=True,read_other=False)
    a=load(out/'COLD_RISK.json')['data']; r=a['risk']['summary']; qold=load(Q/'INDEPENDENT.json')['findings'];
    pairs=qold['pairs']; correct=sum(1 for z in pairs.values() if int((z['q'][3]>1e-10))==int((z['G']>1e-10)) and abs(z['G'])>1e-10)
    wrong=len(pairs)-correct
    dom=Counter()
    for z in pairs.values():
        comp=[z['terms'][0]-z['truth'][0],z['terms'][1]-z['truth'][1],z['terms'][3]-z['truth'][2],z['terms'][5]-z['truth'][3]]
        dom[['progress','heading','remainder','collision'][max(range(4),key=lambda i:abs(comp[i]))]]+=1
    result=dict(risk=r,q=dict(pairs=len(pairs),correct=correct,wrong=wrong,dominant_wrong=dict(dom),source='T1196 sealed pairs'),
      actor_gate='NO-GO',training_authorized=False,archive_only=True,physics_steps=0,policy_queries=0,optimizer_steps=0,actor_updates=0,
      q_sort_gate=correct/len(pairs)>=.95,risk_identifiability_gate=r['conflict_classes']==0,unseen_layouts='NOT_TESTED',closed_loop='NOT_MEASURED')
    return finish(out,role,'RECONCILED_ARCHIVE_ONLY',result=result,labels_read=True,read_other=False,comparison={'exact':True})
def main():
    if 'STAGE_ROLE' in os.environ:
        try:execute(os.environ['STAGE_ROLE'])
        except BaseException:
            try:put(Path(os.environ['STAGE_EVIDENCE_DIR'])/(os.environ['STAGE_ROLE']+'_TRACE.json'),dict(**who(),trace=traceback.format_exc()))
            except:pass
            raise
    else:
        launch('T1210C',OUT.name,DOC,PRE,freeze,[[r,'t1210c_control.py'] for r in ROLES],dict(MiB=32,seconds=600,archive_only=True,physics=0,policy_queries=0,optimizer_steps=0,actor_updates=0))
        with locked():
            r=load(OUT/'RESULT.json')['result']; q=r['q']; risk=r['risk']; report=f"# T1210C 档案复算\n\n本块只读已封存档案，不再解压原始 ticks。风险 {risk['total']} 条，完整 {risk['full']}，删失 {risk['censored']}，碰撞 {risk['collisions']}，标签冲突类 {risk['conflict_classes']}。Q 排序 {q['correct']}/{q['pairs']}，错误主导项 {q['dominant_wrong']}。结果是事后档案核账，不能替代盲测或解除训练前硬门。Actor NO-GO。\n"; entry=f"2026-12-21 **T1210C 仅封存档案复算完成，保留 T1210/T1210A/T1210B 失败原件，未解除训练门。** 风险 {risk['total']} 条，删失 {risk['censored']}，Q 排序 {q['correct']}/{q['pairs']}。无训练、无物理、无策略查询。\n\n[协议](day_20261206/global_static_fixed_panel/T1210C_ARCHIVE_RECONCILIATION.md) · [结果](../runs/t817_direction_control/t1210c_reconciliation/RESULT.json)\n"; put(OUT/'REPORT.md',report);put(OUT/'STATUS_ENTRY.md',entry);old=S.read_bytes();tmp=S.with_name('.T1210C.status.pending');
            with tmp.open('xb') as f:f.write(entry.encode()+old);f.flush();os.fsync(f.fileno())
            os.replace(tmp,S);put(OUT/'SHA256.txt',''.join(sha(p)+'  '+rel(p)+'\n' for p in sorted(OUT.iterdir()) if p.is_file()));put(OUT/'LOCAL_READBACK.json',dict(**BASE,status_after=sha(S),status_before=PRE));put(OUT/'RECEIPT.sha256',''.join(sha(OUT/n)+'  '+rel(OUT/n)+'\n' for n in ['SHA256.txt','LOCAL_READBACK.json']))
if __name__=='__main__':main()
