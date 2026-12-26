"""Post hoc bitwise audit. No MjData, simulation, assembly calls or learned components."""
from pathlib import Path
from collections import Counter
import sys,traceback,fcntl,itertools
import t1091_r1_exporter as x
import t1128_guard as guard
O=guard.O;REG=O/'MASK_PLAN.json'
M=x.V1/'assets/phase10_original_scene.mjb'
def key(p):return str(p.relative_to(x.ROOT))
def plan(g):
    note=x.DOC/'T1128_MASK_NOTE.md'
    assert x.sha(note)=='9cab9ae2a83a7a5d547bb900e525bc0f06dac6fbac21d5f6637ccf01c773ce22'
    r=x.read(O/'RESULT.json');a=x.read(O/'INDEPENDENT.json')
    assert a['status']=='PASS_INDEPENDENT_AUDIT' and a['result_sha']==x.sha(O/'RESULT.json')
    assert a['witness']=='FAIL' and [k for k,v in r['checks'].items() if not v]==['geometry']
    assert all(r['geometry_differences'][k]=={'geom_conaffinity':2.} for k in ('selected','patched','final'))
    files=[note,M,x.RUNS/'t1109_fork/REGISTRATION.json',x.RUNS.parent/'t444_paired_retention/geometry.mjb.gz',
           x.HERE/'t1128_guard.py',x.HERE/'t1128_masks.py',x.HERE/'t1128_masks_independent.py',x.HERE/'t1124_cold.py',
           x.HERE/'t1096_geometry_audit.py',x.HERE/'t1091_r1_export_audit.py',x.HERE/'t1091_r1_exporter.py']
    files.extend(O/n for n in ['REGISTRATION.json','COMPARE_PLAN.json','RESULT.json','INDEPENDENT.json','TRACE.json','selected.mjb','patched.mjb','final.mjb'])
    assert x.sha(M)==r['model_sha']['bare']
    for p in files:
        if p.suffix=='.mjb' and p!=M:assert x.sha(p)==r['model_sha'][p.stem]
    x.write(REG,dict(pins={key(p):x.sha(p) for p in files},post_hoc=True,models=4,max_geoms=128,physics=0,new_bytes=4*2**20,
         resources=g.stats(),**x.identity(),**x.BASE))
def group(m,i,j,posts):
    if not m.geom_bodyid[i] and not m.geom_bodyid[j]:return 'other'
    if m.geom_bodyid[i] and m.geom_bodyid[j]:return 'vehicle_internal'
    w=i if not m.geom_bodyid[i] else j
    return 'posts' if w in posts else 'floor' if int(m.geom_type[w])==0 else 'other_static'
def scan(m):
    assert 0<m.ngeom<=128
    posts=[int(m.geom('real_circle_obs_'+str(j)).id) for j in range(5)]
    attrs=[dict(id=i,name=m.geom(i).name,body=int(m.geom_bodyid[i]),type=int(m.geom_type[i]),ct=int(m.geom_contype[i]),
           ca=int(m.geom_conaffinity[i]),dim=int(m.geom_condim[i])) for i in range(m.ngeom)]
    groups={};allpairs={}
    for i,j in itertools.combinations(range(m.ngeom),2):
        receive=bool((attrs[i]['ct']&attrs[j]['ca'])|(attrs[j]['ct']&attrs[i]['ca']))
        k=group(m,i,j,posts)
        z=groups.setdefault(k,dict(total=0,allowed=0))
        z['total']+=1;z['allowed']+=int(receive)
        allpairs[f'{i}_{j}']=[k,receive]
    vehicles=[i for i in range(m.ngeom) if m.geom_bodyid[i]]
    relevant=[[i,j] for j in posts for i in vehicles if allpairs[f'{min(i,j)}_{max(i,j)}'][1]]
    return dict(ngeom=int(m.ngeom),geoms=attrs,posts=posts,vehicle=vehicles,groups=groups,per_pair=allpairs,
       vehicle_posts=relevant,prescribed=[[int(i),int(j)] for i,j in zip(m.pair_geom1,m.pair_geom2)],
       exclusions=m.exclude_signature.tolist(),body_accept=m.body_conaffinity.tolist(),body_types=m.body_contype.tolist())
def run(g):
    import mujoco as mj
    for k,h in x.read(REG)['pins'].items():g.check();assert x.sha(x.ROOT/k)==h
    m={'bare':mj.MjModel.from_binary_path(str(M)),'selected':mj.MjModel.from_binary_path(str(O/'selected.mjb')),
       'patched':guard.load_baseline(),'final':mj.MjModel.from_binary_path(str(O/'final.mjb'))}
    base=guard.settings(m['patched'])
    x.write(O/'ASSEMBLY_CONTRACT.json',base)
    tested={};comparison={};diff={}
    for k,v in m.items():
        g.check()
        p=M if k=='bare' else O/(k+'.mjb')
        try:guard.validate_bytes(p.read_bytes());accepted=True
        except ValueError:accepted=False
        try:guard.require_assembly(v,base);matched=True
        except ValueError:matched=False
        actual=guard.settings(v)
        tested[k]=dict(file=accepted,configuration=matched,fields=sorted(u for u in actual if base[u]!=actual[u]))
        a=scan(v);comparison[k]=a
        ref=comparison['bare']
        assert ref['ngeom']==a['ngeom'] and list(a['per_pair'])==list(ref['per_pair'])
        diff[k]=dict(changed=[ix for ix,iv in ref['per_pair'].items() if a['per_pair'][ix]!=iv],
            mask_changes=[i for i,(r,s) in enumerate(zip(ref['geoms'],a['geoms'])) if (r['ct'],r['ca'])!=(s['ct'],s['ca'])],
            condim_changes=[i for i,(r,s) in enumerate(zip(ref['geoms'],a['geoms'])) if r['dim']!=s['dim']],
            same_post_pairs=ref['vehicle_posts']==a['vehicle_posts'],same_exclusions=ref['exclusions']==a['exclusions'],
            same_explicit=ref['prescribed']==a['prescribed'])
    wrong=f'{int(guard.PATCH,16)^1:064x}'
    try:guard.validate_bytes((O/'patched.mjb').read_bytes(),wrong);wrong_rejected=False
    except ValueError:wrong_rejected=True
    name=x.read(O/'REGISTRATION.json')['name']
    placement=guard.require_card(m['final'],x.read(x.RUNS/'t1109_fork/REGISTRATION.json')['cards'][name])
    passed=wrong_rejected and placement and all(tested[k]['file']==(k=='patched') and tested[k]['configuration']==(k in ('patched','final')) for k in m)
    bits=all(d['same_post_pairs'] and d['same_exclusions'] and d['same_explicit'] for d in diff.values()) and len(ref['vehicle_posts'])==130
    out=dict(status='PASS_LOADER_CONTROLS' if passed else 'FAIL_LOADER_CONTROLS',post_pairs_unchanged=bits,prior_gate='FAIL_UNCHANGED',
          model_controls=tested,wrong_hash_rejected=wrong_rejected,card_position_check=placement,models=comparison,changes_vs_bare=diff,
          contract_sha=x.sha(O/'ASSEMBLY_CONTRACT.json'),plan_sha=x.sha(REG),physics=0,forward=0,resources=g.stats(),**x.identity(),**x.BASE)
    x.write(O/'MASKS.json',out)
    print(out['status'],bits,tested)
    for k,v in comparison.items():print(k,v['ngeom'],v['groups'],{t:(len(d) if t=='changed' else d) for t,d in diff[k].items()})
if __name__=='__main__':
    with x.locked(),(x.RUNS.parent/'.stage_native_exclusive.lock').open('rb') as file:
        fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
        g=x.Guard();mode=sys.argv[1];assert mode in ('plan','read')
        if mode=='plan':assert not REG.exists()
        else:x.write(O/'MASK_START.json',dict(plan_sha=x.sha(REG),**x.identity()))
        try:(plan if mode=='plan' else run)(g)
        except BaseException:
            x.write(O/('FAILED_MASK_'+mode+'.json'),dict(trace=traceback.format_exc(),**x.identity(),**x.BASE))
            raise
