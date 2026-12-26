"""Post-incident accounting by window. Independent of the endpoint reconstruction."""
from collections import Counter
import json,ast
def count(root,src):
    old=json.loads((root/'t1150_contact/CASES.json').read_text())
    broken=json.loads((root/'t1155_motion/CASES.json').read_text())
    assert old.keys()==broken.keys()
    by_branch={};skipped=Counter()
    for name,r in broken.items():
        key,k=name.split(':');z=old[name]
        assert r['key']==name and r['label']==z['label']
        skipped[z['label']]+=z['n']-r['n']
        assert z['n']-r['n']==int(z['label'] in {'rear','front'})
        by_branch[key]=max(by_branch.get(key,0),int(k)*100+z['n'])
    assert len(by_branch)==648 and skipped==Counter(rear=600,front=216)
    for j in [1154,1155]:
        code=(src/f't{j}_motion.py').read_text()
        fn={f.name:ast.get_source_segment(code,f) for f in ast.parse(code).body if isinstance(f,ast.FunctionDef)}
        assert 'np.linalg.solve' in fn['pred_res'] and 'range(1,z[\'m\']+1)' in fn['predictions']
        assert 'rr=predictions(z,method,coef)' in fn['summarize'] and "('B','H','A')" in fn['summarize']
        assert 'torch.linalg.solve' in fn['main'] and 'coef[fam][method]=(M,V,r)' in fn['main']
        assert 'idx=np.arange(t-1,t-1+m)' in fn['load_all'] and 'h,a,b,b,u*b' in fn['feat']
        assert 'np.repeat(1/r,3)' in fn['fit_numpy'] and 'hist[i,50]' in fn['people']
        assert 'for z in zz:\n   pass' in fn['summarize']
    for i in range(1151,1156):assert not ast.parse((src/f't{i}_audit.py').read_text()).body
    steps=sum(by_branch.values());frames=5*len(by_branch)+len(broken)
    n=sum(z['n'] for z in broken.values())
    folds=len(set(z['family'] for z in broken.values()))
    return dict(windows=len(broken),events=sum(skipped.values()),valid=n,frames=frames,ticks=steps,
        decoded_ticks_three_runs=sum([steps]*3),decoded_frames_three_runs=sum([frames]*3),
        cpu_min_per_run=n+n,gpu_per_run=folds+folds,total_min_two_runs=4*(n+folds))
