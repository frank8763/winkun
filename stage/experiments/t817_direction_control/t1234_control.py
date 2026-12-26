"""Frozen TRAIN-only manifests. No imports of historical launchers."""
from t1178_control import *
import re
P=D/'T1234_TRAIN_TWO_WINDOWS.md'
PRE='ddba61e51c6a65d503693418b749a24953939f85ec46b271810302b6d7919a5a'
def manifest(p):
    return {v[66:]:v[:64] for v in p.read_text().splitlines() if v}
def freeze():
    pins={}
    def pin(f,h=None):
        val=h or sha(f)
        assert pins.setdefault(rel(f),val)==val
    prev=R/'t1233_visible_boundary'
    pin(prev/'RECEIPT.sha256','78eafab2395da172c04f7b9674f5272ccf34c3b138f204cb39d8505f6bebfbca')
    verify(pins)
    for k,h in manifest(prev/'RECEIPT.sha256').items():pin(ROOT/k,h)
    verify(pins)
    ids=set(map(tuple,load(prev/'ACCOUNTING.json')['retired']))
    for f in [*prev.rglob('*OWNER.json'),prev/'WINDOW_AUDIT/REGISTRATION.json',prev/'ACCOUNTING.json',prev/'LOCAL_READBACK.json']:
        z=load(f)
        if 'resource' in z:z=z['resource']
        elif 'health' in z:z=z['health']
        ids.add((z['pid'],z['ticks']))
    paths=R/'t1210b_missing_evidence/REGISTRATION.json'
    auth=R/'t1097_returns/cold/AUTH.json'
    vertex=R/'t1172_train_vertex'
    bank=R/'t1215_translation'
    pin(paths,'88143ec41b0a7b4ec21690cb4a83fb555e3e77b210d5f792f780d31c30ddc337')
    pin(auth,'f4b7b3c65b099a4fe3dea338ac17e6d66b91a91d67a54e07b57ab8362d316c5f')
    pin(vertex/'RECEIPT.sha256','995bf247befb6d954bc5b921a75ea80d3a26d1aa940a44680c084dbb22d63562')
    pin(bank/'CHECK5.json','f80eefc73b0087bad0ea4184d7bb12ff1c63dad356c90f61669300b7c39137c0')
    pin(R/'t1202_motion_risk/FIT.json','2a6cba15558ef6bac42983497010beeb157048cff0edca6d172353e60676642b')
    pin(R/'t1202_motion_risk/Q95.json','3ecf697917012ced5f68c9c7128af3485e484e0bea5c3c59e4ba2c328da450b0')
    verify(pins)
    for k,h in manifest(vertex/'RECEIPT.sha256').items():pin(ROOT/k,h)
    verify(pins)
    check=load(bank/'CHECK5.json')
    assert not check['labels_read'] and set(check['snapshot'])=={rel(bank/(q+'5.json')) for q in ['COLD','MAIN']}
    for k,h in check['snapshot'].items():pin(ROOT/k,h)
    vtx=manifest(vertex/'SHA256.txt')
    raw=load(auth)['pins'];origin=load(paths)
    folders=origin['source']['files']
    folds=origin['source']['family_fold']
    assert len(folds)==32 and set(folds.values())==set(range(5))
    folders['vertex']={(ROOT/s).parent.name:s for s in vtx if s.startswith(rel(vertex)+'/physical/slot') and s.endswith('/decisions.jsonl')}
    assert {k:len(z) for k,z in folders.items()}==dict(fit=648,grid=572,vertex=308)
    dest=dict(fit='t1097_returns',grid='t1167_train_capture',vertex='t1172_train_vertex')
    files={}
    for group,rows in folders.items():
        for k,s in rows.items():
            f=ROOT/s
            assert f.parent.name==k and f.parents[2]==R/dest[group]/'physical'
            assert re.fullmatch('slot[0-9]+',f.parents[1].name) and re.fullmatch('T1097-F[0-9]{4}-V[012]-B[0-9]+',k)
            fam=k.split('-V')[0]
            assert fam in folds and int(hashlib.sha256(('T1091-R1-layout-split-v1|'+fam).encode()).hexdigest(),16)%100<60
            assert k not in files and f.name=='decisions.jsonl'
            if group!='vertex':assert origin['pins'][s]==(raw if group=='fit' else vtx)[s]
            files[k]=s
            for t in [f,f.with_name('ticks.jsonl.gz')]:pin(t,(raw if group=='fit' else vtx)[rel(t)])
    for f in [P,D/'T1091_MIN_REV1_PROTOCOL.md',D/'T1113_ACTOR_DECISION.md',D/'T1202_MOTION_RISK.md',
             D/'T1233_VISIBLE_BOUNDARY_PROTOCOL.md',D/'T1215_TRANSLATION_PROTOCOL.md',D/'T1210_FAILURE_INDEX.md',
             E/'t1234_control.py',E/'t1234_predict.py',E/'t1234_score.py',E/'t1165_compare.py',E/'t1162_control.py',E/'t1168_io.py',
             E/'t1176_gpu.py',E/'t1176_cold_continued.py',E/'t1201_register.py',E/'t1202_control.py',E/'t1202_gpu.py',E/'t1202_cold.py']:
        pin(f)
    verify(pins);retire(ids)
    return pins,ids,dict(files=files,folds=folds,groups={k:sorted(v) for k,v in folders.items()},historical_seen=True,
        holdout=False,source='existing TRAIN only',k=5,windows=[[501,800],[801,900]],dt=.002,q95_old=1.9238976427636034)
if __name__=='__main__':
    stages=['FIXTURE','FORECAST','MAIN_FORECAST','SEAL','INDEPENDENT','MAIN','RESULT']
    launch('T1234','t1234_train_two_windows',P,PRE,freeze,
        [[m,'t1234_predict.py' if m.endswith('FORECAST') else 't1234_score.py'] for m in stages],
        dict(MiB=96,arms=1528,roles_once=True,raw_steps_per_route_max=1375200,training=False))
