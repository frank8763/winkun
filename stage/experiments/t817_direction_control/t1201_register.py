"""Independent locked zero-step registration. No outcome files decoded."""
from t1178_control import *
P=D/'T1201_MOTION_PREFLIGHT.md'
OLD='0e577b8a538b5a27cbb69d6ad7b600eef25acc3de599aa550017a59923a3b2e0'
T=R/'t1097_returns'
A=R/'t1098_readout/preflight'
C=R/'t1167_train_capture'
W=R/'t1173_strict_w'
F=R/'t1200s_archive'
def freeze():
    pins={}
    def pin(p,v=None):
        h=sha(p)
        assert v is None or v==h,p
        assert pins.setdefault(rel(p),h)==h
    pin(F/'FAILURE_RECEIPT.sha256','67d5e2edd3e70b61c06864c85a1e011f85059f7e80d992f80371e18c0c601945')
    for s in (F/'FAILURE_RECEIPT.sha256').read_text().splitlines():pin(ROOT/s[66:],s[:64])
    assert load(F/'FAILURE_READBACK.json')['status_after']==sha(S)==OLD
    ids=set(map(tuple,load(F/'REGISTRATION.json')['retired']))
    for p in [F/'REGISTRATION.json',F/'FAILURE_READBACK.json',*F.glob('*_IDENTITY.json'),*F.glob('*_START.json'),*F.glob('FAILURE_*.json')]:
        if p.name=='FAILURE_READBACK.json' or p.stem.split('_')[-1].isdigit() or not p.name.startswith('FAILURE_'):
            d=load(p)
            if d.get('ticks'):ids.add((d['pid'],d['ticks']))
            pin(p)
    for p in [P,Path(__file__).resolve(),E/'t1201_io.py',E/'t1176_cold_continued.py',E/'t1176_gpu.py',E/'t1168_io.py',E/'t1162_control.py',
              E/'t1091_r1_cold.py',E/'t1091_r1_exporter.py',F/'FAILURE_ADDENDUM.md',F/'FAILURE_REPORT.md',R/'t1200_gap_channels/FAILURE_REPORT.md',
              D/'T1091_MIN_REV1_PROTOCOL.md',D/'T1091_UNCERTAINTY_SAFE_ACTOR_PROTOCOL.md',D/'T1113_ACTOR_DECISION.md',
              D/'T1098_READOUT_PROTOCOL.md',E/'t1178_control.py',E.parent/'retention_memory/resource_isolation.py',
              E.parent/'night_20261130_1201/stage1130_resources.py',ROOT/'run_stage.sh',E/'t1201_cold.py',E/'t1201_main.py',E/'t1201_check.py']:pin(p)
    pin(A/'INDEPENDENT.json','d14d8ccfcc5fbb2a87fec6f86133dff806b66789c9e4e3dcfc7516c35274cd88')
    pin(A/'RESULT.json','f179b99f5c26120a50dff957b3d65ac15c4d79cc34c601f6ece486abb92432d0')
    for k,h in load(A/'RESULT.json')['files'].items():pin(ROOT/k,h)
    pin(T/'split_manifest.json','91872f7e396744b1bff5628e8e0af39281538061d420db5468e47d961bc70b39')
    pin(T/'FIELD_UNIT_MAP.json','abb2b2e0235c57f73ad8d6a1a80acd48b825a39ddcd649c92d0cc3a05000c89c')
    pin(T/'cold/AUTH.json','f4b7b3c65b099a4fe3dea338ac17e6d66b91a91d67a54e07b57ab8362d316c5f')
    pin(C/'physical_PINS.json','31045a29ecc877a0ee209650b282f1e263ff94510ec2230442642192a34a8683')
    pin(W/'FREEZE.json','d986c0ee5ea58432447db9468ea896c973ad643642d45b61b9966e3fac5a766d')
    for key,h in [('TRAIN','main'),('INDEPENDENT','independent')]:
        pin(W/(key+'.json'),load(W/'FREEZE.json')['comparison'][h])
    fam=set(load(T/'split_manifest.json')['TRAIN'])
    for base,src,count in [(T,load(T/'cold/AUTH.json')['pins'],648),(C,load(C/'physical_PINS.json'),572)]:
        paths=[p for p in (base/'physical').glob('slot*/T1097-*/decisions.jsonl') if p.parent.name.split('-V')[0] in fam]
        assert len(paths)==count
        for p in paths:pin(p,src[rel(p)])
    return pins,ids,dict(split=sha(T/'split_manifest.json'),train_families=sorted(fam),manifest=sha(A/'manifest.jsonl'))
if __name__=='__main__':
    launch('T1201','t1201_motion_preflight',P,OLD,freeze,
           [['INDEPENDENT','t1201_cold.py'],['MAIN','t1201_main.py'],['RESULT','t1201_check.py']],
           dict(MiB=64,frames_max_each=10980,train=2214,grid=2052,arms=1220,synthetic_max_each=16,
                geometry_each_max=8532,distances_each_max=4266*2105,radius=.059487946491457305,
                tolerance=1e-9,labels_decoded=0,optimizer_steps=0,physics=0))
