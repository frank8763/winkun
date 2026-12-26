"""One bounded cross-fit on TRAIN. Never dispatch an archived job."""
from t1178_control import *
PRE='bbdad5190bd72c60bb663fa8aa62fc27bb3b7bc4b6a4219906c9eb70600d4b69'
P=D/'T1205_R1C_BODY_YAW_REAR_TILT_PREFLIGHT.md'
orig=R/'t1097_returns'
grid=R/'t1184_wheel_constraint'
outname='t1205_body_yaw_rear_tilt_r1c'

def freeze():
    assert sha(P)=='5dbddd6b287168947a324809967148f4b90899c3ced7550ce830ee38a95de43f'
    pins={}; ids=set()
    for folder,receipt in [('t1204_shared_residual','52447fad824b66066ced347b4e7db9a333343f69848b27b9214133d8cc56e5da'),
                           ('t1185_wheel_score','f7db3e0d712bad7a6a0639e62d9784a396221db73783e9f21c740934ab36a151')]:
        src=R/folder
        assert sha(src/'RECEIPT.sha256')==receipt
        pins[rel(src/'RECEIPT.sha256')]=receipt
        for f in ['RECEIPT.sha256','SHA256.txt']:
            verify({rel(src/f):pins[rel(src/f)]})
            for s in (src/f).read_text().splitlines():
                assert pins.setdefault(s[66:],s[:64])==s[:64]
        reg=load(src/'REGISTRATION.json')
        ids.update(map(tuple,reg['retired']))
        for p in [src/'REGISTRATION.json',src/'CLOSEOUT.json',src/'LOCAL_READBACK.json',*src.glob('*_IDENTITY.json')]:
            d=load(p); ids.add((d['pid'],d['ticks']))
    assert load(R/'t1204_shared_residual/LOCAL_READBACK.json')['status_after']=='714bdd265de738e60f9c93ec7df4eff0ec88143268c6ae3c21ede9d6eee02861'
    old=R/'t1192s_missing_terms/REGISTRATION.json'
    archive=R/'t1098_readout/SHA256.txt'
    assert sha(archive)=='923f9ce5c2ed4f1150f2255cd2db5fdc04d267575c2c50cd3b53b14c637d3e04'
    assert sha(old)=='52120ddc3ff70c9143509283b0aca5f76fb4be43fe9d6b4498aadda7dcff8c55'
    for f in [old,archive,P,D/'T1205_PREFLIGHT_NOTE.md',*E.glob('t1205_*.py'), D/'T1205_BODY_YAW_REAR_TILT_PROTOCOL.md', D/'T1205_R1_BODY_YAW_REAR_TILT_PREFLIGHT.md', R/'t1205_body_yaw_rear_tilt/FAILURE_REPORT.md', R/'t1205_body_yaw_rear_tilt/FAILURE_1797765082728272040.json', R/'t1205_body_yaw_rear_tilt_r1/FAILURE_1797765461585113348.json', *R.glob('t1205_body_yaw_rear_tilt_r1a/FAILURE_*'), *R.glob('t1205_body_yaw_rear_tilt_r1b/FAILURE_*')]:
        assert pins.setdefault(rel(f),sha(f))==sha(f)
    prior={s[66:]:s[:64] for s in archive.read_text().splitlines()}
    train=set(load(orig/'split_manifest.json')['TRAIN'])
    assert len(train)==32
    fold=load(old)['source']['fold']
    fam={}
    for n,z in fold.items():
        assert fam.setdefault(n.split('-V')[0],z)==z
    assert set(fam)==train and len(fold)==572
    files={}
    for key,root,count in [('fit',orig,648),('grid',C,572)]:
        paths={p.parent.name:rel(p) for p in (root/'physical').glob('slot*/T1097*-B*/decisions.jsonl')
               if p.parent.name.split('-V')[0] in train}
        assert len(paths)==count
        for n,f in paths.items():
            family=n.split('-V')[0]
            assert int(hashlib.sha256(('T1091-R1-layout-split-v1|'+family).encode()).hexdigest(),16)%100<60
            for fn in [f,str(Path(f).with_name('ticks.jsonl.gz'))]:
                if key=='fit':assert pins.setdefault(fn,prior[fn])==prior[fn]
                else:assert fn in pins
        files[key]=paths
    assert files['grid'].keys()==fold.keys() and not files['fit'].keys()&fold.keys()
    return pins,ids,dict(files=files,family_fold=fam,grid_seen_train=True,prior_preview='T1205_PREFLIGHT_NOTE.md')

if __name__=='__main__':
    launch('T1205-R1C','t1205_body_yaw_rear_tilt_r1c',P,PRE,freeze,
           [['COLD_BASE','t1205_r1c_run.py'],['INDEPENDENT','t1205_r1c_independent.py'],['RESULT','t1205_r1c_check_base.py']],
           dict(MiB=256,seconds=900,physics_limit=0,init_forward_limit=0,policy_queries_limit=0,
                observable_updates=0,wheel_updates=0,fit_arms=648,grid_arms=572,folds=5,
                labels_read=False,train_only=True,tolerance=1e-9))
