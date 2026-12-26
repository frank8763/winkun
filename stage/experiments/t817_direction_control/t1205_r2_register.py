"""Only unused T1205 original-arm forecasts. Previous preflights are not dispatched."""
from t1205_r2_inputs import *
protocol=D/'T1205_R2_BASELINE_PROTOCOL.md'
prior='856525b6796e1241bdf3720e54cea862f370ceb2b75a80a27c45138e62052412'
def freeze():
    assert sha(protocol)=='ae4006ba92c1f923391a92bdbfaf40a8398d75066a1bc3afb78637eb5189a657'
    pins,ids,src=lineage(preflight,'d1d09a7a6aa5f719b5cfa863f2703e3cb09a293cb4ec0fbc0878c80ce8a0f804',prior)
    assert load(preflight/'RESULT.json')['status']=='PREFLIGHT_INPUT_CONTRACT_PASS'
    for f in [*D.glob('T1205*.md'),*E.glob('t1205*.py'),*(E/'t1205_r2_unregistered').iterdir(),
              orig/'split_manifest.json',orig/'FIELD_UNIT_MAP.json',MODEL,R/'t1128_factory/patched.mjb',
              R.parent/'t444_paired_retention/geometry.mjb.gz',R/'t979_policy/fit/RESULT.json',
              E/'t1176_cold_continued.py',E/'t1176_gpu.py',E/'t1093_gru.py',E/'t1128_guard.py',
              E/'t1091_r1_cold.py',E/'t1091_r1_exporter.py',E/'t965_policy.py',E/'t1178_engine.py',
              E/'t1184_cold.py',E/'t1184_main.py',E/'t1184_wheel.py']:
        assert pins.setdefault(rel(f),sha(f))==sha(f)
    assert len(src['files']['fit'])==648 and len(src['files']['grid'])==572
    assert set(src['family_fold'])==set(load(orig/'split_manifest.json')['TRAIN'])
    for k,p in src['files']['fit'].items():
        assert p in pins and (ROOT/p).parent.name==k and k.partition('-V')[0] in src['family_fold']
    return pins,ids,src
if __name__=='__main__':
    assert not list(R.glob('t1205*r2*'))
    launch('T1205-R2',base_dir.name,protocol,prior,freeze,
           [[r,'t1205_r2_predict.py' if r in ('COLD_BASE','MAIN_BASE') else 't1205_r2_audit.py']
            for r in ['COLD_BASE','MAIN_BASE','CHECK_BASE','INDEPENDENT','RESULT']],
           dict(MiB=256,seconds=900,physics_limit=1166400,policy_queries_limit=11664,
                init_forward_limit=1296,observable_updates=7776,wheel_updates=1296,
                train_only=True,arms=648,frames_per_route=3888,labels_read=False,tolerance=1e-9))
