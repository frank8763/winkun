"""T1126. Matched, observed L versus H prefixes on immutable seen TRAIN data."""
import gzip,json,math,sys,time,traceback,statistics as st
from pathlib import Path
import numpy as np
import t1091_r1_exporter as x
O=x.RUNS/'t1126_prefix'
L=x.RUNS/'t1109_fork';H=x.RUNS/'t1124_two';C=x.RUNS/'t1125_shift'
U=x.RUNS/'t1098_readout/preflight/support_contract.json'
REG=O/'REGISTRATION.json'
WR={'early':(750,825),'late':(1275,1350)}
def rel(p):return str(p.relative_to(x.ROOT))
def save(p,r):
    data=json.dumps(r,sort_keys=True,allow_nan=False,indent=2,default=lambda z:z.item())+'\n'
    assert len(data.encode())+sum(f.stat().st_size for f in O.iterdir())<32*2**20
    with p.open('x') as f:f.write(data)
def root(path,i,n):return path/'physical'/f'slot{i%16}'/f'{n}-B0'
def register(g):
    assert not O.exists()
    sources=[Path(__file__).resolve(),x.HERE/'t1126_independent.py',x.HERE/'t1091_r1_exporter.py',x.HERE/'t1098_fit.py',
             x.HERE/'t1098_data.py',x.HERE/'t1093_gpu.py',x.EX/'retention_memory/resource_isolation.py',
             x.EX/'night_20261130_1201/stage1130_resources.py',x.DOC/'T1126_PREFIX_PROTOCOL.md',U]
    for base,store in [(L,x.RUNS/'t1110_natural/analysis'),(H,H),(C,C)]:
        manifest=store/'SHA256.txt';receipt=store/'LOCAL_READBACK.json'
        assert x.read(receipt)['status']=='PASS_LOCAL_READBACK' and x.read(receipt)['sha256_list']==x.sha(manifest)
        saved={k:h for h,k in (line.split('  ',1) for line in manifest.read_text().splitlines())}
        sources.extend([manifest,receipt])
        if base==C:
            files=[C/k for k in ['REGISTRATION.json','RESULT.json','INDEPENDENT.json']]+sorted(C.glob('*.npz'))
            assert len(files)==21 and x.read(C/'INDEPENDENT.json')['status']=='PASS_INDEPENDENT_RECOMPUTATION'
        else:
            files=[base/k for k in ['REGISTRATION.json','FIELD_UNIT_MAP.json','zero/RESULT.json','verify/RESULT.json',
                'cold/RESULT.json','cold/AUTH.json','analysis/CASES.json','analysis/INDEPENDENT.json','split_manifest.json']]
            reg=x.read(files[0])
            assert x.read(base/'cold/RESULT.json')['status']=='PASS' and x.read(base/'analysis/INDEPENDENT.json')['status']=='PASS_RECOMPUTATION'
            assert reg['sources'][rel(U)]==x.sha(U) and reg['units']==x.sha(files[1])
            assert reg['zero']==x.sha(files[2])==x.sha(files[3])
            for i,n in enumerate(sorted(reg['cards'])):
                files.extend(root(base,i,n)/p for p in ['decisions.jsonl','ticks.jsonl.gz','DONE.json'])
        for f in files:
            g.check()
            assert saved[rel(f)]==x.sha(f),rel(f)
        sources.extend(files)
    l=x.read(L/'REGISTRATION.json');h=x.read(H/'REGISTRATION.json')
    assert all(l[k]==h[k] for k in ('cards','actor_sha','reward_terms','units'))
    assert h['actor_sha']=='851888b5d0ea558f09f7575a4ce032de5c8906a3a9170e8e45e8725a0826dbd9'
    assert x.read(L/'zero/RESULT.json')['cards']==x.read(H/'zero/RESULT.json')['cards']
    assert x.read(L/'split_manifest.json')==x.read(H/'split_manifest.json')
    cards=l['cards']
    assert len(cards)==32 and len({v['family'] for v in cards.values()})==8 and all(x.partition(v['layout'])==v['split']=='TRAIN' for v in cards.values())
    assert l['reward_terms'][6]=='proximity'
    O.mkdir()
    save(REG,dict(pins={rel(f):x.sha(f) for f in sources},names=sorted(cards),split='matched seen TRAIN',actor=l['actor_sha'],
      windows=WR,terms=l['reward_terms'],arms={'L':'t1109_fork/B0','H':'t1124_two/B0'},cap=dict(episodes=64,ticks=115200,frames=1152,
      npz=18,wall=210,bytes=32*2**20),resources=g.stats(),**x.identity(),**x.BASE))

def read_ep(path,i,n,tag,reg):
    base=root(path,i,n)
    with gzip.open(base/'ticks.jsonl.gz','rt') as f:t=list(map(json.loads,f))
    d=list(map(json.loads,(base/'decisions.jsonl').read_text().splitlines()))
    e=x.read(base/'DONE.json')
    assert (e['actor_sha'],e['name'],e['b'],e['steps'],e['status'])==(reg['actor'],n,0,len(t),t[-1]['status'])
    assert len(d)==math.ceil(len(t)/100) and 600<len(t)<=1800
    for k,q in enumerate(d):
        assert q['k']==k and q['frame']['step']==100*k and abs(q['frame']['time']-k*.2)<1e-9
        fixed=(1 if tag=='L' else 4)<=k<=5
        assert q['command']==(dict(a=np.float32([.76,-.90]).tolist(),source='fixed') if fixed else dict(a=q['query'],source='frozen'))
    for j,z in enumerate(t,1):
        assert z['step']==j and abs(z['time']-j*.002)<1e-10 and z['entered']==d[(j-1)//100]['command']['a']
        assert (z['status']=='running')==(j<len(t))
        assert len(z['terms'])==10 and abs(sum(z['terms'])-z['reward'])<1e-10
    label={('real_circle_obs_0',):'front',('real_circle_obs_1',):'rear',():e['status']}[tuple(t[-1]['contact'])]
    assert (label in ['front','rear'])==(e['status']=='collision')
    m=np.array([z['gap'] for z in t])*1000
    first=[next((j for j,a in enumerate(col,1) if a<50),None) for col in m.T]
    vals=dict(steps=len(t),frames=len(d),outcome=label,first=first,min_mm=m.min(0).tolist(),safe=label=='timeout' and len(t)==1800 and not any(first))
    return d,t,vals,m

def yaw(q,T):
    w,a,b,c=q[:,3:7].unbind(1)
    return T.atan2(2*(a*b+w*c),1-2*(b*b+c*c))
def position(tt,hh,dev):
    T=dev.t
    p,q=[dev.tensor([a['qpos'][:7] for a in z]) for z in [tt,hh]]
    a=yaw(q,T);e=yaw(p,T)-a
    dx,dy=((p-q)[:,:2]*1000).unbind(1)
    u=T.cos(a)*dx+T.sin(a)*dy;v=-T.sin(a)*dx+T.cos(a)*dy
    deg=T.rad2deg(T.atan2(T.sin(e),T.cos(e)))
    return T.stack([u,v,deg,abs(v),abs(deg)],1).cpu().numpy()
def bands(A,B,M):
    # A, B and M already aligned at the selected one-based step indices.
    need=(A<B[:,0])|(A>B[:,1])
    sure=(A>=B[:,2])&(A<=B[:,3])
    assert not (need&sure).any()
    return dict(n=len(A),outside=int(need.sum()),inside=int(sure.sum()),undecided=int((~(need|sure)).sum()),
       actual_safe=int(M.sum()),outside_but_actual_safe=int((need&M).sum()),inside_but_actual_unsafe=int((sure&~M).sum()))
def compare_bounds(n,pose,m,geom):
    v=geom[n]
    with np.load(C/(n+'.npz'),allow_pickle=False) as f:
        ti=f['step'];bd=f['bounds_m']*1000
        assert f['valid'].all()
    ix=ti[ti<=len(pose)]
    p=pose[ix-1,0];real=(m[ix-1].min(1)>=50);b=bd[:len(ix)]
    out=dict(**bands(p,b,real),missing=len(ti)-len(ix),witness={})
    for label,(l,r) in WR.items():
        take=(ix>=l)&(ix<=r)
        out[label]=None
        if take.sum()==r-l+1:
            out[label]=dict(**bands(p[take],b[take],real[take]),rear_min_excess_mm=float((p[take]-b[take,0]).min()),
                            front_min_spare_mm=float((b[take,1]-p[take]).min()))
    for j,side in enumerate(['rear','front']):
        k=v['signed']['extrema_steps'][j];row=bd[k-ti[0]]
        data=dict(step=k,necessary_mm=row[j],sufficient_mm=row[j+2],observed=k<=len(pose))
        if data['observed']:
            data.update(pose=pose[k-1].tolist(),actual_gap_mm=m[k-1].tolist(),slack_mm=(1-2*j)*(pose[k-1,0]-row[j]))
        out['witness'][side]=data
    return out

def compute(g):
    reg=x.read(REG)
    for k,h in reg['pins'].items():
        g.check();assert x.sha(x.ROOT/k)==h,k
    cards=x.read(L/'REGISTRATION.json')['cards'];prior=x.read(H/'analysis/CASES.json')
    geom=x.read(C/'RESULT.json')['cases']
    refs=x.read(U)
    assert len(refs['train_actions'])==677 and refs['d_max']==.0618029965255788
    from t1098_fit import Device
    dev=Device(g);T=dev.t
    cloud=dev.tensor(refs['train_actions'])
    results={};ticks=frames=joined=0;err=0.
    for i,n in enumerate(reg['names']):
        dev.check()
        card=cards[n];natural=prior[n]['B0']
        d,t,l,m=read_ep(L,i,n,'L',reg);e,r,h,w=read_ep(H,i,n,'H',reg)
        assert d[0]==e[0] and t[:100]==r[:100] and d[1]['frame']==e[1]['frame'] and d[1]['query']==e[1]['query']
        assert d[1]['command']['a']!=e[1]['command']['a'] and t[100]['entered']!=r[100]['entered']
        assert all(d[k]['command']==e[k]['command'] for k in [4,5])
        assert h['steps']==prior[n]['H']['steps'] and h['safe']==prior[n]['H']['full50']
        for keys,arm in [(d,l),(e,h)]:
            act=dev.tensor([[z['command']['a'],z['query']] for z in keys])
            dist=T.cdist(act.reshape(-1,2),cloud,compute_mode='donot_use_mm_for_euclid_dist').amin(1).reshape(-1,2).cpu().numpy()
            arm['distances']=dist.tolist()
        end=min(len(t)-bool(t[-1]['contact']),len(r)-bool(r[-1]['contact']))
        joint=min(len(t),len(r))
        ticks+=len(t)+len(r);frames+=len(d)+len(e);joined+=end
        dev.check()
        pose=position(t[:end],r[:end],dev)
        with (O/(n+'.npz')).open('xb') as f:
            np.savez_compressed(f,pose=pose,gap_L_mm=m[:end],gap_H_mm=w[:end])
        stats={}
        for label,(a,b) in WR.items():
            q=pose[a-1:b];count=len(q)
            z=dict(observed_steps=count,complete=count==b-a+1)
            if count:
                z.update(median_pose=np.median(q,0).tolist(),L_min_mm=m[a-1:min(b,end)].min(0).tolist(),
                         H_min_mm=w[a-1:min(b,end)].min(0).tolist())
            stats[label]=z
        totals=[];shared=[]
        for rows,arm in ((t,l),(r,h)):
            matrix=dev.tensor([z['terms'] for z in rows[100:]])
            full=matrix.sum(0).cpu().numpy();part=matrix[:joint-100].sum(0).cpu().numpy()
            arm['terms101']=full.tolist()
            arm['G101']=float(full.sum())
            err=max(err,abs(arm['G101']-math.fsum(z['reward'] for z in rows[100:])))
            totals.append(full);shared.append(part)
        full=totals[0]-totals[1];both=shared[0]-shared[1];tail=full-both
        val=dict(delta_G=float(full.sum()),common=float(both.sum()),tail=float(tail.sum()),tail_proximity=float(tail[6]),
           common_proximity=float(both[6]),minus_tail_proximity=float(full.sum()-tail[6]),common_steps=joint-100,extra_L_steps=len(t)-len(r))
        results[n]=dict(width=card['group'],mirror=card['mirror'],speed=card['speed'],family=card['family'],
          natural=['front','rear','timeout'][natural['hit'] if natural['hit']!=None else 2],original_safe=natural['full50'],
          L=l,H=h,common_pose_steps=end,at_400=pose[399].tolist(),at_600=pose[599].tolist(),windows=stats,
          projection=compare_bounds(n,pose,m,geom) if n in geom else None,returns=val)
    assert ticks<=115200 and frames<=1152 and err<1e-8 and len(results)==32
    save(O/'CASES.json',results)
    out=aggregate(results,refs['d_max'])
    save(O/'RESULT.json',dict(**out,case_sha=x.sha(O/'CASES.json'),reg_sha=x.sha(REG),old_ticks=ticks,frames=frames,common_pose_steps=joined,
       pose_columns=['longitudinal_mm','left_mm','yaw_deg','abs_left_mm','abs_yaw_deg'],max_error=err,resources=dev.summary(),actor_gate='NO-GO',
       physics=0,static=0,**x.identity(),**x.BASE))
    print('computed',dev.dev,ticks,frames,joined)

def summarize(rs):
    count=len(rs)
    out=dict(n=count)
    for arm in ('L','H'):
        z=[v[arm] for v in rs]
        out[arm]=dict(**{k:sum(v['outcome']==k for v in z) for k in ['front','rear','timeout','offroad','arrival']},
            safe=sum(v['safe'] for v in z),lost=sum(v['original_safe'] and not v[arm]['safe'] for v in rs),
            new_hit=sum(v['natural']=='timeout' and v[arm]['outcome'] in ('front','rear') for v in rs),
            rear_to_front=sum(v['natural']=='rear' and v[arm]['outcome']=='front' for v in rs),
            rear_to_safe=sum(v['natural']=='rear' and v[arm]['safe'] for v in rs))
    out['paired_safe']=[sum(v['L']['safe']==s and v['H']['safe']==t for v in rs) for s,t in [(1,1),(1,0),(0,1),(0,0)]]
    out['windows']={}
    for phase in ['early','late']:
        z=[v['windows'][phase] for v in rs]
        a=[w for w in z if w['complete']]
        out['windows'][phase]=dict(full=len(a),partial=sum(0<v['observed_steps']<76 for v in z),none=sum(v['observed_steps']==0 for v in z))
        if a:
            out['windows'][phase].update(median_pose=np.median([w['median_pose'] for w in a],0).tolist())
            for arm in ['L','H']:
                out['windows'][phase][arm]=[sum(w[arm+'_min_mm'][j]>=50 for w in a) for j in [0,1]]
    z=[v['windows'] for v in rs if all(w['complete'] for w in v['windows'].values())]
    out['complete_both']=len(z)
    for a in ['L','H']:
        out[a]['early_rear_late_front']=sum(v['early'][a+'_min_mm'][1]>=50 and v['late'][a+'_min_mm'][0]>=50 for v in z)
    if z:
        delta=[v['late']['median_pose'][0]-v['early']['median_pose'][0] for v in z]
        out['longitudinal_change_mm']=[min(delta),st.median(delta),max(delta)]
    return out
def aggregate(data,limit):
    groups={}
    for n,v in data.items():
        tags=['all',v['width'],v['natural'],'mirror'+str(v['mirror']),['slow','fast'][v['speed']]]
        if v['natural']=='rear':tags+=['rear_'+v['width'],'rear_'+['slow','fast'][v['speed']]]
        for k in tags:groups.setdefault(k,[]).append(v)
    info={k:summarize(rs) for k,rs in groups.items()}
    stats={}
    for k in ('unhit','safe'):
        pairs=[]
        for v in data.values():
            l,h=v['L'],v['H']
            d=int(l['safe'])-int(h['safe']) if k=='safe' else int(h['outcome'] in ('front','rear'))-int(l['outcome'] in ('front','rear'))
            if d:pairs.append((v['returns'],d))
        stats[k]={}
        for metric in ('delta_G','common','tail','tail_proximity','minus_tail_proximity'):
            vals=[z[metric]*d for z,d in pairs]
            stats[k][metric]=[sum(w>1e-10 for w in vals),sum(abs(w)<=1e-10 for w in vals),sum(w< -1e-10 for w in vals)]
    swaps={}
    for n,v in data.items():
        if v['speed']:continue
        f=data[n[:-1]+'1']
        assert (v['family'],v['width'],v['mirror'])==(f['family'],f['width'],f['mirror']) and f['speed']==1
        sets=[[a for a in 'LH' if c[a]['safe']] for c in (v,f)]
        left,right=sets
        a,b=[q['returns']['delta_G'] for q in (v,f)]
        swaps[n[:-3]]=dict(safe_sets=sets,unique_swap=len(left)==len(right)==1 and left!=right,
            G='tie' if min(abs(a),abs(b))<=1e-10 else 'flip' if a*b<0 else 'same')
    support={}
    for arm in 'LH':
        ds=np.vstack([v[arm]['distances'] for v in data.values()])
        support[arm]=dict(n=len(ds),max_dist=ds.max(0).tolist(),over=(ds>limit).sum(0).tolist())
        a=info['all'][arm]
        a['gate']='PASS' if not any(support[arm]['over']) and not any(a[k] for k in ('rear','rear_to_front','new_hit','lost','offroad')) and a['rear_to_safe'] else 'FAIL'
    return dict(groups=info,rankings=stats,speed_pairs=swaps,support=support,limit=limit)
if __name__=='__main__':
    with x.locked():
        try:
            g=x.Guard()
            if sys.argv[1]=='register':register(g)
            else:
                assert sys.argv[1]=='readout'
                save(O/'START.json',dict(**x.identity(),registration=x.sha(REG)))
                compute(g)
        except BaseException:
            if O.exists():save(O/f'FAIL_{time.time_ns()}.json',dict(error=traceback.format_exc(),**x.identity(),**x.BASE))
            raise
