"""One-shot T1215 controller. No imported historical entry point is launched."""
from t1178_control import *
from t1165_compare import match
from t1215_score import RISK,CLOCK,BASEQ,INDEX
from t1192s_register import partition
BASEINPUT=R/'t1184_wheel_constraint'
PRIOR=R/'t1214_joint_failure_audit'
DOC=D/'T1215_TRANSLATION_PROTOCOL.md'
TEST=D/'T1215_SYNTHETIC.json'
OUT=R/'t1215_translation'
STATUS='631be0c3ae780ffdd52bc8b5443a190164c7862b48f905cd970139039f48a75d'
ROLES='COLD5 MAIN5 CHECK5 COLD6 MAIN6 CHECK INDEPENDENT MAIN RESULT'.split()
def index_file(p):
    return {s[66:]:s[:64] for s in p.read_text().splitlines() if s}
def freeze():
    assert sha(DOC)=='b165bc4ec1a2503561d949bc92f785415f7bb9ae0e7390c38e233fbc617ef68f'
    test=load(TEST);verify(test['sources'])
    assert test['real_rows']==0 and test['status']=='SYNTHETIC_ONLY'
    pins={};ids={(test['pid'],test['ticks'])}
    def pin(p,h=None):
        if h is None:h=sha(p)
        assert pins.setdefault(rel(p),h)==h
    for p,h in [(BASEINPUT,'8eb32a72c1922f63656d1a843ddc56a376f32b40aa4c56642386f98279b8ae54'),
                (BASEQ,'259a8fd3ed6daaf9ca97e59d89108be9e9a19dfc539c44d87e580da43bd3f51b'),
                (RISK,'c4ae8cff6e5f4581e1a50a85cbe38727ed881bf35cda7be6e2183b6f3c6e1558')]:
        assert sha(p/'RECEIPT.sha256')==h
        pin(p/'RECEIPT.sha256',h)
        ledger=index_file(p/'RECEIPT.sha256');verify(ledger)
        for f,v in ledger.items():pin(ROOT/f,v)
    receipt=PRIOR/'RECEIPT.sha256'
    pin(receipt,'c86c6b929c678180780bc6cdfe3da366c4c378fabea31dd1204354c836e6848b')
    for f,v in index_file(receipt).items():pin(PRIOR/f,v)
    for f,v in load(PRIOR/'REGISTRATION.json')['inputs'].items():pin(ROOT/f,v)
    ledger=index_file(BASEQ/'SHA256.txt')
    for d in (BASEINPUT,CLOCK,BASEQ,RISK,INDEX):
        c=load(d/'CLOSEOUT.json')
        pin(d/'CLOSEOUT.json');pin(d/'REGISTRATION.json',c['registration'])
        reg=load(d/'REGISTRATION.json')
        ids.update(map(tuple,reg['retired']))
        for x in [reg,c,*[load(f) for f in d.glob('*_IDENTITY.json')]]:
            if x.get('ticks'):ids.add((x['pid'],x['ticks']))
        for f,h in c['completed'].items():
            if f.endswith('.json'):pin(ROOT/f,h)
    verify(pins);retire(ids)
    for f in [TEST,DOC,D/"T1215_ADMISSION_NOTE.md",*E.glob('t1215*.py'),E/'t1192s_register.py',E/'t1178_control.py',E/'t1178_engine.py',
              E/'t1179_cold.py',E/'t1179_main.py',E/'t1177_gpu.py',E/'t1134_projection.py',E/'t1168_io.py',
              E/'t1162_control.py',E/'t1165_compare.py',E/'t1128_guard.py',E/'t1091_r1_exporter.py',
              E/'t1091_r1_cold.py',E/'t965_policy.py',R/'t1128_factory/ASSEMBLY_CONTRACT.json',
              R/'t1128_factory/patched.mjb',R.parent/'t444_paired_retention/geometry.mjb.gz',
              D/'T1091_MIN_REV1_PROTOCOL.md',D/'T1113_ACTOR_DECISION.md',D/'T1212_TRAIN_FIRST_ALERT_PROTOCOL.md',
              D/'T1196_REMAINDER_EVENT_PROTOCOL.md',D/'T1214_JOINT_FAILURE_AUDIT_PROTOCOL.md']:
        pin(f,ledger.get(rel(f)))
    files={p.parent.name:rel(p) for p in (C/'physical').glob('slot*/T1097*-B*/decisions.jsonl')}
    for f in files.values():pin(ROOT/f,ledger[f])
    verify(pins)
    check=load(BASEQ/'CHECK.json');assert check['labels_read'] is False
    blocks=check['blocks']
    r=load(BASEINPUT/'COLD5.json')['findings'];fold=partition(r)
    assert fold['fold']==load(BASEQ/'REGISTRATION.json')['source']['fold']
    assert len(blocks)==143 and sorted(files)==sorted(r)==sorted(sum(blocks.values(),[]))
    assert len(files)==572 and fold['families']==32
    return pins,ids,dict(files=files,blocks=blocks,**fold,T1214_identity='SHA only, no archived PID',
                        T1213R2='CLOSEOUT + T1214 pin',blind=False)
def agree(x,y):
    stat=dict(numeric=0,exact=0,max_error=0.)
    match(x,y,stat)
    return stat
def check(out,role):
    import torch as t
    assert not (out/'INDEPENDENT_START.json').exists()
    k=5 if role=='CHECK5' else 6
    a,b=[out/f'{prefix}{k}.json' for prefix in ['COLD','MAIN']]
    docs=[load(a),load(b)]
    assert docs[0]['wall_ns']<load(out/f'MAIN{k}_START.json')['wall_ns']
    assert all(not d['read_other'] and not d['labels_read'] for d in docs)
    assert docs[0]['engine_sha']==docs[1]['engine_sha']
    stat=agree(*(v['pred'] for v in docs))
    snap={rel(f):sha(f) for f in (a,b)}
    src=load(out/'REGISTRATION.json')['source']
    hist={}
    for v in docs:
        value=v['pred'];arms=value['arms']
        assert sorted(arms)==sorted(src['files'])
        for name,row in arms.items():
            assert hist.setdefault(row['input'][0],src['fold'][name])==src['fold'][name]
        if k==5:
            assert len(hist)==72 and len(value['pairs'])==858 and len(value['inter'])==143
            for ns in src['blocks'].values():
                assert len({arms[n]['input'][0] for n in ns})==1
                x,y=zip(*(arms[n]['a'] for n in ns))
                assert x[0]==x[1]<x[2]==x[3] and y[0]==y[2]<y[1]==y[3]
            z=t.tensor(list(value['pairs'].values())+list(value['inter'].values()),device='cuda',dtype=t.float64)
            assert z.shape==(1001,13) and (z[:,:10].sum(1)-z[:,12]).abs().max().item()<=1e-9
        f=t.tensor([v['members'] for v in arms.values()],device='cuda')
        h=t.where(f>0,f,999).amin(2).median(1).values
        assert t.where(h<=300,h,0).tolist()==[w['h300']['first'] for w in arms.values()]
    if k==6:
        chk=load(out/'CHECK5.json')
        assert chk['wall_ns']<load(out/'COLD6_START.json')['wall_ns']
        snap.update(chk['snapshot']);snap[rel(out/'CHECK5.json')]=sha(out/'CHECK5.json')
    verify(snap)
    finish(out,role,'K5_LOCKED' if k==5 else 'BOTH_LOCKED',labels_read=False,snapshot=snap,
           agreement=stat,engine_identical=True,histories=len(hist),fold_crossings=0)
def result(out):
    a,b=[load(out/(v+'.json')) for v in ['INDEPENDENT','MAIN']]
    assert a['wall_ns']<load(out/'MAIN_START.json')['wall_ns'] and a['gate']==b['gate']==sha(out/'CHECK.json')
    comparison=agree(a['findings'],b['findings']);x=b['findings']
    summary={k:z for k,z in x.items() if k not in ('risk','pairs','inter')}
    idx=set(x['progress35']+x['seven']+x['remaining']+['T1097-F0035-V0:0:23','T1097-F0062-V1:31:23'])
    focus={n:v for n,v in x['risk'].items() if v['group']=='last' or not v['5']['exact'] or not v['6']['exact']
        or n.endswith(('B1128','B1021','B1106','B1107','B1172','B1150','B1151'))}
    finish(out,'RESULT','TRAIN_TRANSLATION_DIAGNOSTIC_ONLY',summary=summary,comparison=comparison,
           risk_focus=focus,Q_focus={k:x['pairs'][k] for k in sorted(idx)},B1128_inter=x['inter']['T1097-F0062-V1:31'],
           checks={k:sha(out/(k+'.json')) for k in ROLES[:-1]},physical_collection=0,internal_steps=7207200,
           training_authorized=False,development=0,calibration_rows=0,blind=False,
           still_blocked=['independent risk coverage and calibration','development Q ordering','continuous support',
           'joint risk-return direction','whole run 50 mm and conversion','gradient and unseen layouts','stricter error gates'])
def run(role):
    out=start(role);assert out==OUT
    if role in ('CHECK5','CHECK'):check(out,role)
    elif role in ('COLD5','COLD6','MAIN5','MAIN6'):
        from t1215_predict import predict
        predict(role,out)
    elif role in ('INDEPENDENT','MAIN'):
        from t1215_score import score
        score(role,out)
    else:
        assert role=='RESULT';result(out)
if __name__=='__main__':
    if os.environ.get('STAGE_ROLE'):run(os.environ['STAGE_ROLE'])
    elif sys.argv[1:]==['--register-once']:
        launch('T1215',OUT.name,DOC,STATUS,freeze,[[v,'t1215_control.py'] for v in ROLES],
           dict(MiB=128,seconds=1350,per_role=150,TRAIN=572,folds=5,replicas=9,steps=7207200,
                synthetic_steps=12600,actions_read='current only, plus frozen imagined controls',
                workers=[8,9,10,11,12,13,15],tolerance=1e-9,tie=1e-10,training_authorized=False))
    else:raise SystemExit('single pre-registered entry only')
