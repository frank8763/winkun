"""TRAIN archive-only accounting. No imports of failed T1210 entry points."""
from t1178_control import *
from t1165_compare import match
import numpy as np
import math,itertools,re
from collections import Counter,defaultdict
OUT=R/'t1210b_missing_evidence'
DOC=D/'T1210B_MISSING_EVIDENCE.md'
PRE='4060083382c624068ccdfc59c0e1fa3102c12f0c26138d67a45c9994c09372e9'
L=R/'t1209f_sealed_audit'
F=R/'t1097_returns'
A=R/'t1169_frozen_transfer'
B=R/'t1170_steer_boundary'
Q=R/'t1196_remainder_event'
Y=R/'t1199_tail_yaw'
P=R/'t1205_body_yaw_rear_tilt_r3'
W=R/'t1205_body_yaw_rear_tilt_r3a_score'
OLD=[R/'t1210_observability',R/'t1210a_observability']
receipts={L:'cab6b033874cfa235cdd247b30ddb627989d11ee238040f1a31c4e9662c459ec',
 A:'8649cf38be4361feaa68371e49c4563ebd516b7c361f7b76798494ee0ea8adbb',
 B:'e46be48f8128f8791eb7c8bd863763f4befaadeef3bc37de1b6b2144588806c6',
 Q:'259a8fd3ed6daaf9ca97e59d89108be9e9a19dfc539c44d87e580da43bd3f51b',
 Y:'51bf1a8cc2ea7935bcffec438db74b69ade491de00b52cc8770241df489a2e9e',
 W:'5d0d9bbbd95182dead35b3f87cb51f7bd511bdb735561bdb72053bf984250d39',
 C:'458c21934faf81baac7d0f9c21c801ca573a9d148593c0e659140c91a0b2536b'}
roles='COLD_VIEW MAIN_VIEW CHECK COLD_RISK MAIN_RISK RISK_CHECK COLD_Q MAIN_Q RESULT'.split()
def ledger(p):return {s[66:]:s[:64] for s in p.read_text().splitlines() if s}
def freeze():
    pins={};db={};ids=set()
    def add(p,source=None):
        h=sha(p);key=rel(p)
        if source is not None:assert source[key]==h,key
        assert pins.setdefault(key,h)==h
    assert sha(DOC)=='60aecaf0f50b2c01c2e373d986cf049e4ecb96094862652258feb376e1e6654a'
    for path,expected in zip(OLD,['0eb7361381caf0257bd98a24173ab56e02a5f6ce4e26541b188caa2747a44455','df25b109011caf9b4c35c8424ceb7f3d8d454656fed2b83806968ece2cede84f']):
        f=path/'REGISTRATION.json';assert sha(f)==expected
        v=load(f);ids.update(map(tuple,v['retired']))
        assert len(list(path.glob('FAILURE*')))==1 and not (path/'COLD_LABEL.json').exists()
        for p in path.iterdir():
            add(p)
            if p==f or p.name.endswith(('_IDENTITY.json','_TRACE.json')) or p.name.startswith('FAILURE'):
                z=load(p);ids.add((z['pid'],z['ticks']))
        add(E/v['roles'][0][1],v['pins']);add(ROOT/v['protocol'],v['pins'])
    for d,h in receipts.items():
        p=d/'RECEIPT.sha256';assert sha(p)==h
        add(p);add(d/'SHA256.txt',ledger(p));db[d]=ledger(d/'SHA256.txt')
    m=R/'t1098_readout/SHA256.txt'
    assert sha(m)=='923f9ce5c2ed4f1150f2255cd2db5fdc04d267575c2c50cd3b53b14c637d3e04'
    add(m);db[F]=ledger(m)
    add(L/'REGISTRATION.json',db[L]);add(L/'LOCAL_READBACK.json',ledger(L/'RECEIPT.sha256'))
    assert load(L/'LOCAL_READBACK.json')['status_after']==PRE
    src=load(L/'REGISTRATION.json')['source'];fold=src['family_fold']
    for p in ['FIELD_UNIT_MAP.json','split_manifest.json']:add(F/p,db[F])
    assert len(fold)==32 and set(fold)==set(load(F/'split_manifest.json')['TRAIN'])
    for k in fold:assert int(hashlib.sha256(('T1091-R1-layout-split-v1|'+k).encode()).hexdigest(),16)%100<60
    for part,d,size in [('fit',F,648),('grid',C,572)]:
        assert len(src['files'][part])==size
        for n,v in src['files'][part].items():
            p=ROOT/v;assert p.parent.name==n and n.split('-V')[0] in fold and d in p.parents
            add(p,db[d]);add(p.with_name('DONE.json'),db[d])
    for tag,route in [('COLD','INDEPENDENT'),('MAIN','MAIN')]:
        for d in [A,B]:add(d/(route+'.json'),db[d])
        for d in [Q,Y]:
            for suffix in [tag+'5.json','CHECK.json','RESULT.json']:add(d/suffix,db[d])
        add(Y/(tag+'5.npy'),db[Y])
        for suffix in [tag+'_INPUT.json',tag+'_GAP_distances.npy','CHECK_GAP.json']:add(P/suffix,db[W])
    for p in [DOC,*E.glob('t1210b_*.py'),E/'t1165_compare.py',E/'t1162_control.py',E/'t1091_r1_cold.py',
              D/'T1091_MIN_REV1_PROTOCOL.md',D/'T1113_ACTOR_DECISION.md',D/'T1097_RETURNS_PROTOCOL.md',D/'T1098_READOUT_PROTOCOL.md',D/'T1199_TAIL_YAW_PROTOCOL.md']:add(p)
    return pins,ids,src
def read(k):return load(OUT/(k+'.json'))
def compare(part):
    a,b=[read(tag+'_'+part) for tag in ('COLD','MAIN')]
    assert a['wall_ns']<read('MAIN_'+part+'_START')['wall_ns'] and not a['read_other'] and not b['read_other']
    s=dict(numeric=0,exact=0,max_error=0.)
    match(a['data'],b['data'],s)
    pins={}
    for z in [a,b]:
        f=OUT/(z['role']+'.json');pins[rel(f)]=sha(f);pins.update(z['arrays'])
    if part=='VIEW':
        assert not a['labels_read'] and not b['labels_read']
        x,y=[np.load(OUT/(t+'_VIEW.npy'),allow_pickle=False) for t in ['COLD','MAIN']]
        assert x.shape==y.shape==(1220,1220)
        s['matrix_max']=float(np.max(abs(x-y)));assert s['matrix_max']<=1e-9
    verify(pins)
    return a['data'],s,pins
def execute(role):
    assert start(role)==OUT
    ix=roles.index(role);src=read('REGISTRATION')['source']
    if ix:assert read(roles[ix-1])['wall_ns']<read(role+'_START')['wall_ns']
    if ix+1<len(roles):assert not (OUT/(roles[ix+1]+'_START.json')).exists()
    if role in ['CHECK','RISK_CHECK','RESULT']:
        part={'CHECK':'VIEW','RISK_CHECK':'RISK','RESULT':'Q'}[role]
        data,c,pins=compare(part)
        if role!='RESULT':return finish(OUT,role,'SEALED',snapshot=pins,comparison=c,labels_read=role!='CHECK')
        return finish(OUT,role,'RETROSPECTIVE_ONLY',comparison=c,snapshot=pins,
            risk=read('COLD_RISK')['data']['summary'],value=data['summary'],risk_compare=read('RISK_CHECK')['comparison'],
            input_compare=read('CHECK')['comparison'],prior_protocol_validation=False,training_authorized=False,
            physics=0,tick_decodes=0,development_rows=0,calibration_rows=0,unseen_layouts='NOT_TESTED',direction='UNRESOLVED')
    tag,part=role.split('_');cold=tag=='COLD'
    arrays={}
    if part=='VIEW':
        from t1210b_view import run
        data,x=run(src,tag)
        p=OUT/(role+'.npy')
        with p.open('xb') as f:np.save(f,x,allow_pickle=False);f.flush();os.fsync(f.fileno())
        assert np.array_equal(x,np.load(p,allow_pickle=False));arrays[rel(p)]=sha(p)
    else:
        gate=read('CHECK');assert gate['status']=='SEALED' and not gate['labels_read'];verify(gate['snapshot'])
        u=read(tag+'_VIEW')['data']
        if part=='RISK':
            from t1210b_risk import run
            data=run(src,tag,u,np.load(OUT/(tag+'_VIEW.npy'),allow_pickle=False))
        else:
            gate=read('RISK_CHECK');assert gate['status']=='SEALED';verify(gate['snapshot'])
            from t1210b_value import run
            data=run(tag,u,read(tag+'_RISK')['data'])
    finish(OUT,role,'ARCHIVE_ONLY',data=data,arrays=arrays,read_other=False,labels_read=part!='VIEW',device='cpu' if cold else 'cuda:0')
if __name__=='__main__':
    if 'STAGE_ROLE' in os.environ:
        try:execute(os.environ['STAGE_ROLE'])
        except BaseException:
            put(OUT/(os.environ['STAGE_ROLE']+'_TRACE.json'),dict(**who(),trace=traceback.format_exc(),**BASE))
            raise
    else:launch('T1210B',OUT.name,DOC,PRE,freeze,[[r,'t1210b_control.py'] for r in roles],
        dict(MiB=128,seconds=1350,roles=9,TRAIN=4266,arms=1220,max_frames_per_arm=9,DONE_per_risk=1220,
        distances=1220**2,person_steps=1144000,contrasts=858,interactions=143,subsets=16,versions=3,
        tolerance=1e-9,physics=0,tick_decodes=0,training_authorized=False,prior_protocol_failed=True))
