"""T1210 read-only observability, censoring, first-contact and Q-order audit.
No simulator stepping, fitting, optimizer step, actor update, or policy query.
"""
from t1178_control import *
import t1178_control as ctl
import hashlib, json, math, gzip, itertools, os, re, statistics, traceback
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np

OUT = R/'t1210_observability'
PROTOCOL = D/'T1210_OBSERVABILITY_CONTRACT.md'
PRIOR = '4060083382c624068ccdfc59c0e1fa3102c12f0c26138d67a45c9994c09372e9'
LAST = R/'t1209f_sealed_audit'
ORIG = R/'t1097_returns'
GRID = R/'t1167_train_capture'
Q = R/'t1196_remainder_event'
QTAIL = R/'t1199_tail_yaw'
HEAD = R/'t1169_frozen_transfer'
OLDQ = R/'t1170_steer_boundary'
R3 = R/'t1205_body_yaw_rear_tilt_r3'
SCORE = R/'t1205_body_yaw_rear_tilt_r3a_score'
ROOTS = {
    LAST:'cab6b033874cfa235cdd247b30ddb627989d11ee238040f1a31c4e9662c459ec',
    Q:'259a8fd3ed6daaf9ca97e59d89108be9e9a19dfc539c44d87e580da43bd3f51b',
    QTAIL:'51bf1a8cc2ea7935bcffec438db74b69ade491de00b52cc8770241df489a2e9e',
    HEAD:'8649cf38be4361feaa68371e49c4563ebd516b7c361f7b76798494ee0ea8adbb',
    OLDQ:'e46be48f8128f8791eb7c8bd863763f4befaadeef3bc37de1b6b2144588806c6',
    SCORE:'5d0d9bbbd95182dead35b3f87cb51f7bd511bdb735561bdb72053bf984250d39',
}
# Correct the one source hash at registration time from the exact receipt.
ROOTS[Q] = '259a8fd3ed6daaf9ca97e59d89108be9e9a19dfc539c44d87e580da43bd3f51b'
ROOTS[GRID] = '458c21934faf81baac7d0f9c21c801ca573a9d148593c0e659140c91a0b2536b'
ROLES = ['COLD_VIEW','MAIN_VIEW','CHECK','COLD_LABEL','MAIN_LABEL','RESULT']
TERMS = ['progress','heading_motion','distance','step','success','collision','proximity','smoothness','near_goal_speed','stalled']
SIDES = ['01','02','03','12','13','23']

def hash_obj(x):
    return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def ledger(f):
    return {s[66:]:s[:64] for s in f.read_text().splitlines() if len(s)>=66}

def pin_file(p,pins,db=None):
    k=rel(p); h=sha(p)
    if db is not None:
        assert db.get(k)==h,(k,db.get(k),h)
    assert pins.setdefault(k,h)==h

def files_for(src):
    for part in ('fit','grid'):
        for n,a in src['files'][part].items():
            yield ROOT/a
            yield ROOT/a.replace('decisions.jsonl','ticks.jsonl.gz')
            yield ROOT/a.replace('decisions.jsonl','DONE.json')

def freeze():
    assert sha(PROTOCOL)=='5bdec3a84e5bacf758fdba9ccae46a50cb270bebc8f421e62b6b4ef6c2534f65'
    assert sha(S)==PRIOR
    pins={}; ids=set()
    # Archive receipts and every member listed by their SHA ledger.
    for d,h in ROOTS.items():
        rec=d/'RECEIPT.sha256'
        if not rec.exists():
            # t1098 and t1097 use SHA256.txt as their immutable receipt source.
            rec=d/'SHA256.txt'
        assert sha(rec)==h,(d,sha(rec),h)
        pin_file(rec,pins)
        db=ledger(rec)
        if (d/'SHA256.txt').exists(): pin_file(d/'SHA256.txt',pins,db)
        for k,v in db.items():
            p=ROOT/k
            if p.exists(): pins[k]=v; assert sha(p)==v,k
    oldledger=R/'t1098_readout/SHA256.txt'
    assert sha(oldledger)=='923f9ce5c2ed4f1150f2255cd2db5fdc04d267575c2c50cd3b53b14c637d3e04'
    pin_file(oldledger,pins)
    # Stable source manifest and the last sealed audit.
    lastreg=load(LAST/'REGISTRATION.json')
    assert load(LAST/'LOCAL_READBACK.json')['status_after']==PRIOR
    src=lastreg['source']
    assert len(src['family_fold'])==32 and len(src['files']['fit'])==648 and len(src['files']['grid'])==572
    for p in files_for(src):
        assert p.exists(),p
        # Source files are present in the last registration pins or its receipt ledger.
        if rel(p) in lastreg['pins']:
            assert sha(p)==lastreg['pins'][rel(p)]
        pins[rel(p)]=sha(p)
    # Pin model-free sealed predictions. These are only read before labels.
    for p in [LAST/'REGISTRATION.json',LAST/'LOCAL_READBACK.json',Q/'COLD5.json',Q/'CHECK.json',Q/'RESULT.json',
              QTAIL/'COLD5.json',QTAIL/'CHECK.json',QTAIL/'RESULT.json',HEAD/'INDEPENDENT.json',HEAD/'MAIN.json',
              OLDQ/'INDEPENDENT.json',OLDQ/'MAIN.json',R3/'COLD_INPUT.json',R3/'COLD_GAP.json',
              R3/'CHECK_GAP.json',SCORE/'COLD_SCORE.json',SCORE/'RESULT_SUMMARY.json',
              ORIG/'FIELD_UNIT_MAP.json',ORIG/'split_manifest.json']:
        assert p.exists(),p; pins[rel(p)]=sha(p)
    for p in [PROTOCOL,Path(__file__).resolve(),E/'t1178_control.py',E/'t1165_compare.py',
              D/'T1091_MIN_REV1_PROTOCOL.md',D/'T1113_ACTOR_DECISION.md',D/'T1097_RETURNS_PROTOCOL.md',D/'T1098_READOUT_PROTOCOL.md']:
        pins[rel(p)]=sha(p)
    # Retire all known process identities from parent audits.
    for d in [LAST,Q,QTAIL,HEAD,OLDQ,SCORE]:
        for p in d.glob('*.json'):
            try:
                z=load(p)
                if z.get('pid') and z.get('ticks'): ids.add((z['pid'],z['ticks']))
            except Exception: pass
    ids.update(map(tuple,lastreg['retired']))
    return pins,ids,src

def get(role): return load(OUT/(role+'.json'))
def pred_doc(name): return load(HEAD/'INDEPENDENT.json')['findings']['pred'][name]
def q_doc(): return load(Q/'COLD5.json')['predictions']['arms']
def blocks(): return load(Q/'CHECK.json')['blocks']
def parse_decision(path,k):
    lines=[json.loads(x) for x in path.read_text().splitlines()]
    assert len(lines)>k and all(int(x['k'])==i for i,x in enumerate(lines))
    rows=lines[k-5:k+1]
    assert len(rows)==6
    hist=[x['frame']['packet'] for x in rows]
    a=lines[k]['command']['a']
    assert len(hist)==6 and len(hist[0])==120 and len(a)==2
    assert rows[-1]['observation_hash']==hash_obj(hist)
    assert rows[-1]['action_hash']==hash_obj(a)
    assert abs(float(rows[-1]['frame']['time'])-k/5.0)<1e-8
    return rows[-1]['observation_hash'], rows[-1]['action_hash'], a

def source_names(src):
    out=[]
    for part in ('fit','grid'):
        for n,a in sorted(src['files'][part].items()): out.append((n,ROOT/a,part))
    return out

def pred_view(src, use_gpu=False):
    # Prediction phase is labels-free. Existing frozen readouts are treated as sealed inputs.
    qarms=q_doc(); b=blocks(); names=[]; risk=[]; seen=defaultdict(list)
    for n,p,part in source_names(src):
        for k in (5,6):
            if n+':'+str(k) not in load(HEAD/'INDEPENDENT.json')['findings']['pred']: continue
            oh,ah,a=parse_decision(p,k)
            z=pred_doc(n+':'+str(k))
            cls=int(z[5]); prob=[float(v) for v in z[3]]
            names.append(dict(name=n,part=part,k=k,observation_hash=oh,action_hash=ah,action=[float(v) for v in a],
                              cls=cls,prob=prob,mu_mm=[float(v) for v in z[1]],sigma_mm=[float(v) for v in z[2]],
                              lower_mm=[float(v) for v in z[1]],coverage=bool(z[7])))
            seen[(k,oh,ah)].append(n)
    # Store the Q readout and its pre-label pair graph, all from the frozen fifth-packet view.
    qrows={}
    for n,z in qarms.items():
        qrows[n]=dict(name=n,fold=z['fold'],pred_q=float(z['scores'][3]),pred_components=[float(z['terms'][0]),float(z['terms'][1]),float(z['terms'][3]),float(z['terms'][5])],
                      pred_terms=[float(v) for v in z['terms']],action=[float(v) for v in z['a']],input=z['input'])
    pairs=[]
    for g,ns in sorted(b.items()):
        assert len(ns)==4
        for i,j in itertools.combinations(range(4),2):
            lo,hi=ns[i],ns[j]
            pairs.append(dict(group=g,side=str(i)+str(j),lo=lo,hi=hi,
                              pred_delta_q=qrows[hi]['pred_q']-qrows[lo]['pred_q'],
                              pred_delta_components=[qrows[hi]['pred_components'][u]-qrows[lo]['pred_components'][u] for u in range(4)],
                              same_history=qrows[lo]['input'][0]==qrows[hi]['input'][0],fold=qrows[lo]['fold']))
    summary=dict(total_risk_rows=len(names),risk_classes=len(seen),duplicate_classes=sum(len(v)>1 for v in seen.values()),
                 max_duplicate_size=max(map(len,seen.values())) if seen else 0,
                 q_arms=len(qrows),q_pairs=len(pairs),q_groups=len(b),
                 q_pairs_same_history=sum(p['same_history'] for p in pairs))
    data=dict(risk=names,q_arms=qrows,q_pairs=pairs,summary=summary,
              prediction_contract=dict(labels_read=False,physics_steps=0,policy_queries=0,optimizer_steps=0,actor_updates=0))
    mat=np.asarray([[r['k'],r['cls'],*r['prob']] for r in names],dtype=np.float64)
    return data,mat

def read_ticks(path):
    with gzip.open(path,'rt') as f: rows=[json.loads(x) for x in f]
    assert rows and all(int(x['step'])==i+1 for i,x in enumerate(rows))
    assert all(abs(float(x['time'])-(i+1)*.002)<1e-9 for i,x in enumerate(rows))
    assert all(abs(sum(x['terms'])-x['reward'])<1e-9 for x in rows)
    return rows

def risk_labels(src,pred):
    # This runs only after CHECK sealed. Labels are decoded once, with explicit censoring.
    pmap={(x['name'],x['k']):x for x in pred['risk']}; rows=[]
    for n,path,part in source_names(src):
        tickpath=Path(str(path).replace('decisions.jsonl','ticks.jsonl.gz'))
        ticks=read_ticks(tickpath)
        for k in (5,6):
            key=(n,k)
            if key not in pmap: continue
            fut=ticks[100*k:100*k+300]
            assert fut
            last=fut[-1]; full=len(fut)==300
            collision=last['status']=='collision'
            contact=last.get('contact',[])
            role='rear' if 'real_circle_obs_1' in contact else 'front' if 'real_circle_obs_0' in contact else 'other' if collision else 'none'
            y=1 if collision else 0 if full else None
            censor=None if (collision or full) else last['status']
            ev_step=len(fut) if collision else None
            below=[]
            for j in (0,1):
                z=next((i+1 for i,x in enumerate(fut) if float(x['gap'][j])<.05),None); below.append(z)
            rows.append(dict(name=n,k=k,part=part,pred_cls=pmap[key]['cls'],pred_prob=pmap[key]['prob'],
                             actual_role=role,y_collision=y,full_window=full,censoring_reason=censor,
                             observed_steps=len(fut),collision_step=ev_step,first_below_steps=below,
                             terminal_status=last['status']))
    by={(r['name'],r['k']):r for r in rows}
    known=[r for r in rows if r['y_collision'] is not None]
    exact=[r for r in known if ({0:'none',1:'front',2:'rear'}.get(r['pred_cls'],'other')==r['actual_role'])]
    rear=[r for r in known if r['actual_role']=='rear']
    duplicate={}
    # Reuse pre-label class keys, then check conflicting outcomes only among known labels.
    cls=defaultdict(list)
    for r in rows:
        # original input key is stable and available from prediction table
        x=next(v for v in pred['risk'] if v['name']==r['name'] and v['k']==r['k'])
        cls[(r['k'],x['observation_hash'],x['action_hash'])].append(r)
    conflicts=[]
    for key,v in cls.items():
        labels={x['actual_role'] for x in v if x['y_collision'] is not None}
        if len(labels)>1: conflicts.append(dict(key=list(key),labels=sorted(labels),rows=[x['name'] for x in v]))
    return dict(rows=rows,summary=dict(total=len(rows),known=len(known),full=sum(r['full_window'] for r in rows),censored=sum(r['y_collision'] is None for r in rows),
              collisions=sum(r['y_collision']==1 for r in rows),rear_known=len(rear),rear_role_correct=sum(r['pred_cls']==2 for r in rear),known_role_correct=len(exact),
              first_rear_observed=sum(r['actual_role']=='rear' and r['collision_step'] is not None for r in rear),
              conflict_classes=len(conflicts),conflicts=conflicts,
              role_counts=dict(Counter(r['actual_role'] for r in known)),
              censor_counts=dict(Counter(r['censoring_reason'] for r in rows if r['censoring_reason']))),by=by)

def q_labels(src,pred):
    arms=pred['q_arms']; out={}
    for n,z in arms.items():
        # Q graph is the 572 grid TRAIN arms only.
        path=next(path for nn,path,part in source_names(src) if nn==n)
        ticks=read_ticks(Path(str(path).replace('decisions.jsonl','ticks.jsonl.gz')))
        fut=ticks[500:]
        actual_terms=[math.fsum(float(x['terms'][j]) for x in fut) for j in range(10)]
        act=[actual_terms[0],actual_terms[1],math.fsum(actual_terms[j] for j in (2,3,4,6,7,8,9)),actual_terms[5]]
        out[n]=dict(actual_components=act,actual_q=math.fsum(act),terminal=fut[-1]['status'],steps=len(fut),collision=bool(fut[-1].get('contact')),
                    actual_terms=actual_terms)
    pair_out=[]
    for p in pred['q_pairs']:
        lo,hi=p['lo'],p['hi']; a,b=out[lo],out[hi]
        pd=p['pred_delta_q']; ad=b['actual_q']-a['actual_q']; pc=p['pred_delta_components']; ac=[b['actual_components'][j]-a['actual_components'][j] for j in range(4)]
        ps=0 if abs(pd)<=1e-10 else (1 if pd>0 else -1); ats=0 if abs(ad)<=1e-10 else (1 if ad>0 else -1)
        err=[pc[j]-ac[j] for j in range(4)]
        typ=['progress','heading','remainder','collision'][max(range(4),key=lambda j:abs(err[j]))]
        pair_out.append(dict(**p,actual_delta_q=ad,actual_delta_components=ac,pred_sign=ps,actual_sign=ats,correct=ps==ats and ats!=0,
                             error_components=err,dominant_error=typ,lo_terminal=a['terminal'],hi_terminal=b['terminal'],
                             lo_steps=a['steps'],hi_steps=b['steps'],risk_window_collision=[a['collision'],b['collision']]))
    wrong=[p for p in pair_out if not p['correct']]
    summary=dict(pairs=len(pair_out),correct=sum(p['correct'] for p in pair_out),wrong=len(wrong),
                 dominant_wrong=dict(Counter(p['dominant_error'] for p in wrong)),
                 wrong_by_side=dict(Counter(p['side'] for p in wrong)),
                 wrong_same_termination=sum(p['lo_terminal']==p['hi_terminal'] for p in wrong),
                 wrong_different_steps=sum(p['lo_steps']!=p['hi_steps'] for p in wrong),
                 wrong_collision_window=sum(any(p['risk_window_collision']) for p in wrong),
                 q_components=dict(predicted=['P','A','R','B'],actual=['progress','heading','remainder','collision']))
    return dict(pairs=pair_out,summary=summary,arms=out)

def execute(role):
    out=start(role)
    reg=load(out/'REGISTRATION.json'); src=reg['source']; idx=ROLES.index(role)
    if idx: assert load(out/(ROLES[idx-1]+'.json'))['wall_ns'] < load(out/(role+'_START.json'))['wall_ns']
    if role in ('COLD_VIEW','MAIN_VIEW'):
        data,mat=pred_view(src,use_gpu=role.startswith('MAIN'))
        return finish(out,role,'PREDICTIONS_SEALED',data=data,labels_read=False,read_other=False,arrays=save_array(out,role,mat),device='cpu' if role.startswith('COLD') else 'cuda:0')
    if role=='CHECK':
        a,b=load(out/'COLD_VIEW.json'),load(out/'MAIN_VIEW.json')
        assert not a['labels_read'] and not b['labels_read']
        assert a['data']==b['data']
        x=np.load(out/'COLD_VIEW.npy'); y=np.load(out/'MAIN_VIEW.npy'); assert x.shape==y.shape and np.max(np.abs(x-y))<=1e-12
        return finish(out,role,'PREDICTIONS_RECONCILED',comparison=dict(max_error=float(np.max(np.abs(x-y))),exact=True),snapshot={'COLD_VIEW':sha(out/'COLD_VIEW.json'),'MAIN_VIEW':sha(out/'MAIN_VIEW.json'),'COLD_VIEW.npy':sha(out/'COLD_VIEW.npy'),'MAIN_VIEW.npy':sha(out/'MAIN_VIEW.npy')},labels_read=False,read_other=False)
    assert load(out/'CHECK.json')['status']=='PREDICTIONS_RECONCILED'
    pred=load(out/'COLD_VIEW.json')['data']
    if role in ('COLD_LABEL','MAIN_LABEL'):
        risk=risk_labels(src,pred)
        q=q_labels(src,pred)
        data=dict(risk=risk,q=q,labels_read=True,read_other=False)
        return finish(out,role,'LABELS_SCORED',data=data,labels_read=True,read_other=False,device='cpu' if role.startswith('COLD') else 'cuda:0')
    a,b=load(out/'COLD_LABEL.json'),load(out/'MAIN_LABEL.json')
    assert a['data']==b['data']
    risk=a['data']['risk']; q=a['data']['q']
    result=dict(risk=risk['summary'],q=q['summary'],actor_gate='NO-GO',training_authorized=False,
                labels_read=True,physics_steps=0,policy_queries=0,optimizer_steps=0,actor_updates=0,
                q_sort_gate=q['summary']['correct']/q['summary']['pairs']>=.95,
                risk_identifiability_gate=risk['summary']['conflict_classes']==0,
                censoring_contract='explicit',unseen_layouts='NOT_MEASURED',closed_loop='NOT_MEASURED')
    return finish(out,role,'RECONCILED_TRAIN_ONLY',result=result,labels_read=True,read_other=False,comparison={'exact':True})

def save_array(out,role,x):
    p=out/(role+'.npy')
    with p.open('xb') as f: np.save(f,x,allow_pickle=False); f.flush(); os.fsync(f.fileno())
    assert np.array_equal(x,np.load(p,allow_pickle=False))
    return {rel(p):sha(p)}

def report_and_seal():
    out=OUT
    with locked():
        reg=load(out/'REGISTRATION.json'); result=load(out/'RESULT.json'); cold=load(out/'COLD_LABEL.json')['data']; q=cold['q']['summary']; risk=cold['risk']['summary']
        report=(f"# T1210 可辨识性、首碰删失与 Q 排序独审\n\n"
                f"仅使用已见 TRAIN，风险读出 {risk['total']} 条，完整窗 {risk['full']}，删失 {risk['censored']}，已知碰撞 {risk['collisions']}，后碰 {risk['rear_known']}。\n\n"
                f"风险重复输入类 {risk['conflict_classes']} 个标签冲突类。Q 成对排序 {q['correct']}/{q['pairs']}，错误 {q['wrong']}。错误主导分量 {q['dominant_wrong']}。相同终止的错序 {q['wrong_same_termination']}，终止步不同 {q['wrong_different_steps']}。\n\n"
                f"本块没有物理步、策略查询、拟合、优化器步或 Actor 更新。删失没有被当作安全负例。风险、Q、连续支持、闭环与未见布局硬门仍须另行通过，Actor 保持 NO-GO。\n")
        entry=(f"2026-12-21 **T1210 只读独审完成，风险可辨识性与后碰删失合同已核清，Q 排序仍未达门。** "
               f"风险读出 {risk['total']} 条，完整窗 {risk['full']}，删失 {risk['censored']}，已知碰撞 {risk['collisions']}，Q 排序 {q['correct']}/{q['pairs']}。"
               f"本块零物理、零拟合、零策略查询、零 Actor 更新，门槛未全过，Actor NO-GO。\n\n"
               f"[协议](day_20261206/global_static_fixed_panel/T1210_OBSERVABILITY_CONTRACT.md) · [报告](../runs/t817_direction_control/t1210_observability/REPORT.md) · [登记](../runs/t817_direction_control/t1210_observability/REGISTRATION.json) · [独审](../runs/t817_direction_control/t1210_observability/COLD_LABEL.json) · [主算](../runs/t817_direction_control/t1210_observability/MAIN_LABEL.json) · [结果](../runs/t817_direction_control/t1210_observability/RESULT.json)\n")
        put(out/'REPORT.md',report); put(out/'STATUS_ENTRY.md',entry)
        payload=[]
        for p in out.iterdir():
            if p.is_file(): payload.append((rel(p),sha(p)))
        put(out/'SHA256.txt',''.join(h+'  '+n+'\n' for n,h in sorted(payload)))
        verify({n:h for n,h in payload})
        old=S.read_bytes(); merged=entry.encode()+old; tmp=S.with_name('.T1210.status.pending')
        assert not tmp.exists() and sha(S)==reg['prior_status']
        with tmp.open('xb') as f:f.write(merged);f.flush();os.fsync(f.fileno())
        os.replace(tmp,S); assert S.read_bytes()==merged
        put(out/'RECEIPT.sha256',''.join(sha(out/n)+'  '+rel(out/n)+'\n' for n in ['SHA256.txt','LOCAL_READBACK.json']))
        # Local readback after status write uses no old PID as a scientific result.
        put(out/'LOCAL_READBACK.json',dict(**BASE,items=len(payload),all_sha256_equal=True,status_before=reg['prior_status'],status_after=sha(S),result_sha=sha(out/'RESULT.json')))
        # Rewrite receipt after readback, preserving both files.
        out/'RECEIPT.sha256'
        (out/'RECEIPT.sha256').unlink()
        put(out/'RECEIPT.sha256',''.join(sha(out/n)+'  '+rel(out/n)+'\n' for n in ['SHA256.txt','LOCAL_READBACK.json']))

def main():
    if 'STAGE_ROLE' in os.environ:
        try: execute(os.environ['STAGE_ROLE'])
        except BaseException:
            out=Path(os.environ['STAGE_EVIDENCE_DIR'])
            try: put(out/(os.environ['STAGE_ROLE']+'_TRACE.json'),dict(**who(),trace=traceback.format_exc()))
            except Exception: pass
            raise
    else:
        launch('T1210','t1210_observability',PROTOCOL,PRIOR,freeze,[[r,'t1210_control.py'] for r in ROLES],
               dict(MiB=256,seconds=900,roles=len(ROLES),physics=0,policy_queries=0,optimizer_steps=0,actor_updates=0,
                    risk_rows=1220,q_pairs=858,tolerance=1e-9,labels_after_prediction_seal=True))
        report_and_seal()
if __name__=='__main__': main()
