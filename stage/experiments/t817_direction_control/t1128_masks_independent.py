"""Second pass over immutable model metadata, reconstructing collision permits as sets of bit positions."""
import fcntl,json,hashlib,gzip,traceback
from pathlib import Path
import t1091_r1_exporter as x
O=x.RUNS/'t1128_factory'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def bits(word):
    v=int(word)%(2**32)
    return {i for i in range(32) if v//2**i%2==1}
def verify(g):
    import mujoco as mj
    plan=x.read(O/'MASK_PLAN.json')
    for k,h in plan['pins'].items():g.check();assert sha(x.ROOT/k)==h,k
    agg=x.read(O/'MASKS.json')
    assert agg['plan_sha']==sha(O/'MASK_PLAN.json') and agg['contract_sha']==sha(O/'ASSEMBLY_CONTRACT.json')
    contract=x.read(O/'ASSEMBLY_CONTRACT.json')
    fixed=hashlib.sha256(gzip.decompress((x.RUNS.parent/'t444_paired_retention/geometry.mjb.gz').read_bytes())).hexdigest()
    assert fixed=='349c988bbdf19a6557be9c86070d8515a088f98b3a14dcb20de5e36730f6f3b8'
    paths=[x.V1/'assets/phase10_original_scene.mjb',O/'selected.mjb',O/'patched.mjb',O/'final.mjb']
    allsets=[];layers={};counters={};placements=0;checks=0;slots=0
    for name,p in zip(['bare','selected','patched','final'],paths):
        g.check()
        saved=agg['models'][name];ctl=agg['model_controls'][name]
        m=mj.MjModel.from_binary_path(str(p))
        assert (sha(p)==fixed)==ctl['file']==(name=='patched')
        assert m.ngeom==saved['ngeom']<=128
        posts=[m.geom('real_circle_obs_%d'%i).id for i in range(5)]
        mobile=[i for i in range(m.ngeom) if int(m.geom_bodyid[i])>0]
        assert posts==saved['posts'] and mobile==saved['vehicle']
        settings={}
        for k in contract:
            if k.startswith('vehicle_'):v=getattr(m,k[len('vehicle_'):])[mobile].tolist()
            elif k=='timestep':v=float(m.opt.timestep)
            elif k=='cone':v=int(m.opt.cone)
            elif k=='noslip':v=int(m.opt.noslip_iterations)
            elif k=='actuator_names':v=[m.actuator(i).name for i in range(m.nu)]
            elif k=='geom_names':v=[m.geom(i).name for i in range(m.ngeom)]
            else:v=getattr(m,k).tolist()
            settings[k]=v
        assert len(settings)>=45 and {'geom_conaffinity','actuator_ctrlrange','jnt_range','actuator_forcerange','actuator_gainprm','vehicle_geom_size','vehicle_geom_pos','actuator_biasprm','geom_condim','dof_armature','dof_damping'}<=settings.keys()
        assert sorted(k for k,v in settings.items() if v!=contract[k])==ctl['fields']
        assert (contract==settings)==ctl['configuration']==(name in ['patched','final'])
        slots+=len(settings)
        if name=='final':
            c=x.read(x.RUNS/'t1109_fork/REGISTRATION.json')['cards']['T1109-F0003-W0-V0']
            for j,idx in enumerate(posts):
                assert int(m.geom_type[idx])==5 and m.geom_pos[idx].tolist()==c['origin'][j]+[.25]
                assert m.geom_size[idx,0]==c['radius'][j] and m.geom_size[idx,1]==.25
                placements+=1
        values=[];layers[name]={};groups={}
        for i in range(m.ngeom):
            ct=int(m.geom_contype[i]);ca=int(m.geom_conaffinity[i])
            assert saved['geoms'][i]==dict(id=i,body=int(m.geom_bodyid[i]),name=m.geom(i).name,
                        ct=ct,ca=ca,dim=int(m.geom_condim[i]),type=int(m.geom_type[i]))
            values.append((bits(ct),bits(ca)))
        assert saved['body_accept']==m.body_conaffinity.tolist() and saved['body_types']==m.body_contype.tolist()
        assert saved['exclusions']==m.exclude_signature.tolist() and saved['prescribed']==[[int(m.pair_geom1[j]),int(m.pair_geom2[j])] for j in range(m.npair)]
        post=[];flips=[];before=agg['models']['bare'];here=agg['changes_vs_bare'][name]
        for right in range(1,m.ngeom):
            for left in range(right):
                key=f'{left}_{right}'
                v={left,right}.intersection(mobile)
                if len(v)==2:kind='vehicle_internal'
                elif not v:kind='other'
                else:
                    world=left+right-next(iter(v))
                    kind='posts' if world in posts else 'floor' if int(m.geom_type[world])==int(mj.mjtGeom.mjGEOM_PLANE) else 'other_static'
                ok=bool(values[left][0].intersection(values[right][1]) or values[right][0].intersection(values[left][1]))
                assert saved['per_pair'][key]==[kind,ok]
                if kind=='posts' and ok:post.append((next(iter(v)),world))
                if before['per_pair'][key]!=[kind,ok]:flips.append(key)
                row=groups.setdefault(kind,dict(total=0,allowed=0));row['total']+=1;row['allowed']+=int(ok)
                if ok:layers[name].setdefault(kind,set()).add(key)
                checks+=1
        assert groups==saved['groups'] and len(saved['per_pair'])==m.ngeom*(m.ngeom-1)//2
        assert sorted(post)==sorted(map(tuple,saved['vehicle_posts']))
        allsets.append(set(post))
        assert sorted(flips)==sorted(here['changed'])
        ids=[i for i,a in enumerate(before['geoms']) if (a['ct'],a['ca'])!=(m.geom_contype[i],m.geom_conaffinity[i])]
        dim=[i for i,a in enumerate(before['geoms']) if a['dim']!=m.geom_condim[i]]
        assert ids==here['mask_changes'] and dim==here['condim_changes']
        assert (before['exclusions']==saved['exclusions'])==here['same_exclusions']
        assert (before['prescribed']==saved['prescribed'])==here['same_explicit']
        counters[name]=dict(total_pairs=len(saved['per_pair']),groups=groups,changed=len(flips),
           changed_indices=ids,condim_indices=dim,explicit=int(m.npair),exclusions=int(m.nexclude),post_pairs=len(post))
    same=all(z==allsets[0] and len(z)==130 for z in allsets)
    assert same==all(z['same_post_pairs'] for z in agg['changes_vs_bare'].values())
    diff={}
    for kind in counters['bare']['groups']:
        a=layers['bare'].get(kind,set());b=layers['final'].get(kind,set())
        diff[kind]=dict(removed=len(a-b),added=len(b-a),retained=len(a&b))
    assert agg['wrong_hash_rejected'] and int(fixed,16)!=(int(fixed,16)^1) and placements==5
    assert agg['status']=='PASS_LOADER_CONTROLS'
    out=dict(status='PASS_INDEPENDENT_BITSET_AND_LOADER_AUDIT',prior_entry='FAIL_UNCHANGED',all_vehicle_post_sets_equal=same,
       counts=counters,baseline_vs_final=diff,config_fields_per_model=slots//4,bitset_pairs=checks,final_post_checks=placements,
       result_sha=sha(O/'MASKS.json'),physics=0,forward=0,resources=g.stats(),**x.identity(),**x.BASE)
    x.write(O/'MASKS_INDEPENDENT.json',out)
    print(out)
if __name__=='__main__':
    with x.locked(),(x.RUNS.parent/'.stage_native_exclusive.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        g=x.Guard()
        x.write(O/'MASK_AUDIT_START.json',dict(result_sha=sha(O/'MASKS.json'),**x.identity()))
        try:verify(g)
        except BaseException:
            x.write(O/'FAILED_MASK_AUDIT.json',dict(trace=traceback.format_exc(),**x.identity(),**x.BASE))
            raise
