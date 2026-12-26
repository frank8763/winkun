"""T1130 offline readout. All cases are seen TRAIN. No rollout, fitting or policy queries."""
import fcntl,gzip,json,math,traceback,time
from pathlib import Path
import numpy as np
import t1091_r1_exporter as x
from t1098_fit import Device
O=x.RUNS/'t1130_turn'
A=O/'analysis'
P=x.DOC/'T1130_TURN_AUTH.json'
C=x.RUNS/'t1098_readout/preflight/support_contract.json'
arms='NLR'
contrasts=['R-L','L-N','R-N']
def ep(n,i,b):
    if n.endswith('_O') and b<2:
        folder=x.RUNS/('t1111_early' if b==0 else 't1109_fork')
        tail=n[:-2]+'-B0'
    else:folder=O;tail=f'{n}-B{b}'
    path=folder/'physical'/f'slot{i%16}'/tail
    with gzip.open(path/'ticks.jsonl.gz','rt') as f:tt=list(map(json.loads,f))
    return tt,list(map(json.loads,(path/'decisions.jsonl').read_text().splitlines())),x.read(path/'DONE.json')
def classify(u,v):
    return 'tie' if min(abs(u),abs(v))<=1e-10 else 'opposite' if u*v<0 else 'same'
def count(items,keys):
    return {k:items.count(k) for k in keys}
def outcomes(z):
    return dict(n=len(z),**count([t['end'] for t in z],['rear','front','both','other','arrival','timeout','offroad','missing']),
        breach=[sum(t['first'][j]!=None for t in z) for j in [0,1]],full=sum(t['full'] for t in z),
        complete_clean=sum(t['complete_clean'] for t in z),median_min_mm=float(np.median([min(t['mm']) for t in z])) if z else None)
def compare(z):
    out={}
    for flag in ['clean','full']:
        sub=[r for r in z if r[flag]]
        vals={'n':len(sub)}
        for name in ['G','common','tail','tail_proximity','G_minus_tail_proximity']:
            u=np.array([r[name]*r[flag] for r in sub])
            vals[name]=[int((u>1e-10).sum()),int((np.abs(u)<=1e-10).sum()),int((u< -1e-10).sum())]
        vals['wrong_to_right']=sum(r['G']*r[flag]<-1e-10 and r['G_minus_tail_proximity']*r[flag]>1e-10 for r in sub)
        vals['right_to_wrong']=sum(r['G']*r[flag]>1e-10 and r['G_minus_tail_proximity']*r[flag]<-1e-10 for r in sub)
        out[flag]=vals
    return out
def readout(g):
    reg=x.read(O/'REGISTRATION.json');cold=x.read(O/'cold/RESULT.json');auth=x.read(P)
    assert x.sha(P)=='6a12185391a59f8b50f1cc0cf22acf370076e3cdfb30856db6d9f84efc39b91a'
    assert cold['status']=='PASS' and cold['source_sha']==x.sha(O/'cold/AUTH.json')
    assert (cold['episodes'],cold['new_episodes'],cold['prefixes'])==(192,128,128)
    assert cold['gap_error']<2e-8 and cold['packet_error']<=3e-7 and max(cold['control_error'],cold['time_error'])<=1e-10
    assert reg['reward_terms'][6]=='proximity' and reg['cards']==auth['cards']
    assert x.read(O/'SERVICE_EXIT.json')['service']['Result']=='success'
    cards=reg['cards'];names=sorted(n[:-2] for n in cards if n.endswith('_O'))
    assert len(names)==32 and all(x.partition(c['layout'])==c['split']=='TRAIN' for c in cards.values())
    refs=[P,x.DOC/'T1130_TURN_PROTOCOL.md',C,*[O/r for r in ['SERVICE_EXIT.json','REGISTRATION.json','cold/AUTH.json','cold/RESULT.json']],
          *[x.HERE/(s+'.py') for s in ['t1093_gpu','t1098_fit','t1098_data','t1130_score','t1130_independent']]]
    for pins in (auth['pins'],reg['sources'],x.read(O/'cold/AUTH.json')['pins']):
        for k,h in pins.items():
            g.check();assert x.sha(x.ROOT/k)==h,k
    A.mkdir()
    x.write(A/'PLAN.json',dict(pins={str(p.relative_to(x.ROOT)):x.sha(p) for p in refs},episodes_per_route=192,
            new_physics=0,seconds_per_route=210,order=['command','query'],**x.identity(),**x.BASE))
    contract=x.read(C);limit=contract['d_max']
    assert len(contract['train_actions'])==677 and limit==.0618029965255788
    dev=Device(g);t=dev.t
    cases={};pairs={};fork={};obs={};actions=[];order=[];error=0.
    for i,name in enumerate(names):
        for side in 'OM':
            n=name+'_'+side
            dev.check()
            episodes=[ep(n,i,b) for b in range(3)]
            block=cases[n]={};pairs[n]={};obs[n]={}
            buffer=np.zeros((3,1700,10))
            for b,(tt,ds,done) in enumerate(episodes):
                dev.check()
                a=arms[b];m=len(tt)
                assert 100<m==done['steps']<=1800 and ds[1]['frame']['step']==100 and done['actor_sha']==reg['actor_sha']
                assert tt[-1]['status']==done['status'] and len(ds)==math.ceil(m/100)
                assert tt[:100]==episodes[0][0][:100] and ds[0]==episodes[0][1][0]
                assert all(ds[1][j]==episodes[0][1][1][j] for j in ('frame','query','observation_hash'))
                assert tt[100]['entered']==ds[1]['command']['a']
                ids=tt[-1]['contact']
                assert bool(ids)==(done['status']=='collision')
                end={('real_circle_obs_0',):'front',('real_circle_obs_1',):'rear',('real_circle_obs_0','real_circle_obs_1'):'both'}.get(tuple(ids),'other') if ids else done['status']
                gaps=np.array([v['gap'] for v in tt])*1000
                early=[int(np.argmax(col<50))+1 if np.any(col<50) else None for col in gaps.T]
                mm=gaps.min(0).tolist()
                valid=m==1800 and not ids and end in ['timeout','arrival']
                block[a]=dict(steps=m,end=end,contact=ids,first=early,mm=mm,complete_clean=valid,full=valid and min(mm)>=50,
                  G=done['rows'][0]['rtg'],support=[])
                buffer[b,:m-100]=[z['terms'] for z in tt[100:]]
                obs[n][a]={k:ds[k]['frame'] for k in (4,5) if k<len(ds)}
                actions.extend([[z['command']['a'],z['query']] for z in ds]);order.extend([(n,a,k) for k in range(len(ds))])
            assert len({tuple(z[0][100]['ctrl']) for z in episodes})==len({tuple(z[1][1]['command']['a']) for z in episodes})==3
            row=episodes[0][1][1]
            fork[n]=(row['frame']['inner'][-1]['pose'],row['query'])
            acc=dev.tensor(buffer).cumsum(1)
            for j,a in enumerate(arms):
                block[a]['terms']=acc[j,-1].tolist()
                error=max(error,abs(sum(block[a]['terms'])-block[a]['G']))
            for key in contrasts:
                left,right=key[0],key[2];p,q=map(arms.index,[left,right])
                l,r=block[left],block[right]
                shared=min(l['steps'],r['steps'])-100
                d=acc[p]-acc[q];same=d[shared-1];tail=d[-1]-same
                change=l['G']-r['G']
                pairs[n][key]=dict(common_steps=shared,extra_steps=l['steps']-r['steps'],common_terms=same.tolist(),tail_terms=tail.tolist(),
                    common=same.sum().item(),tail=tail.sum().item(),G=change,tail_proximity=tail[6].item(),G_minus_tail_proximity=change-tail[6].item(),
                    clean=int(not l['contact'])-int(not r['contact']),full=int(l['full'])-int(r['full']),mm=min(l['mm'])-min(r['mm']))
                error=max(error,abs(change-d[-1].sum().item()))
    assert len(order)==cold['frames'] and error<=1.e-8
    train=dev.tensor(contract['train_actions']);dist=[]
    for batch in dev.tensor(actions).reshape(-1,2).split(256):
        dev.check()
        dist.append(t.cdist(batch,train,compute_mode='donot_use_mm_for_euclid_dist').amin(1).cpu().numpy())
    ds=np.concatenate(dist).reshape(-1,2)
    for j,(n,a,k) in enumerate(order):
        assert len(cases[n][a]['support'])==k
        cases[n][a]['support'].append(ds[j].tolist())
    summary={};speeds={};mirrors={}
    for side in 'OM':
        group=[n+'_'+side for n in names];rear=[n for n in group if cases[n]['N']['end']=='rear']
        sums=summary[side]=dict(arms={},contrasts={},swaps={},visibility={})
        for a in arms:
            z=sums['arms'][a]=outcomes([cases[n][a] for n in group])
            z['rear_cases']={k:outcomes([cases[n][a] for n in rear if k=='all' or cards[n]['group']==k or ('slow','fast')[cards[n]['speed']]==k])
                             for k in ['all','narrow','wide','slow','fast']}
            z['lost']=[n for n in group if cases[n]['N']['full'] and not cases[n][a]['full']]
            z['added']=[n for n in group if not cases[n]['N']['contact'] and cases[n][a]['contact']]
            s=np.array([v for n in group for v in cases[n][a]['support']])
            z['support']=dict(n=len(s),outside=(s>limit).sum(0).tolist(),max=s.max(0).tolist())
            z['physical_pass']=not any([z['rear'],z['both'],z['other'],z['rear_cases']['all']['front'],z['added'],z['lost'],z['offroad'],z['missing']]) and z['rear_cases']['all']['full']>0
        for key in contrasts:sums['contrasts'][key]=compare([pairs[n][key] for n in group])
        rows={}
        for slow in group[::2]:
            fast=slow.replace('V0_','V1_')
            assert cards[slow]['speed']==0 and cards[fast]['speed']==1
            rec=rows[slow]=dict(fast=fast,sets={},visibility={},G_order=classify(pairs[slow]['R-L']['G'],pairs[fast]['R-L']['G']),
                                y_sign='+' if cards[slow]['velocity'][1][1]>0 else '-')
            for opts in ['LR','NLR']:
                rec['sets'][opts]=[''.join(a for a in opts if cases[k][a]['full']) for k in [slow,fast]]
            for a in 'LR':
                for k in (4,5):
                    l=obs[slow][a].get(k);r=obs[fast][a].get(k)
                    vis=None
                    if l and r:
                        vis=dict(hits=[f['role_ids'].count(1) for f in (l,r)],different=l['packet']!=r['packet'],
                            delta=max(abs(p-q) for p,q in zip(l['packet'],r['packet'])))
                    rec['visibility'][a+str(k)]=vis
        speeds[side]=rows
        for opts in ['LR','NLR']:
            sets=[z['sets'][opts] for z in rows.values()]
            sums['swaps'][opts]=dict(swap=sum(len(l)==len(r)==1 and l!=r for l,r in sets),same=sum(len(l)==len(r)==1 and l==r for l,r in sets),
                 neither=sum(not l and not r for l,r in sets))
        sums['G_order']=count([v['G_order'] for v in rows.values()],['opposite','same','tie'])
        for key in ['L4','L5','R4','R5']:
            seen=[(v['y_sign'],v['visibility'][key]) for v in rows.values() if v['visibility'][key] is not None]
            sums['visibility'][key]=dict(missing=16-len(seen),both=sum(all(v['hits']) for _,v in seen),either=sum(any(v['hits']) for _,v in seen),
              different=sum(v['different'] for _,v in seen),plus_minus_diff=[sum(v['different'] for s,v in seen if s==j) for j in '+-'])
    for n in names:
        o=n+'_O';m=n+'_M'
        (p,u),(q,v)=fork[o],fork[m]
        mirrors[n]=dict(registered_delta=[p[0]-q[0],p[1]+q[1]-2*cards[o]['pose'][1],p[2]+q[2],u[0]-v[0],u[1]+v[1]],
            same_end=[cases[o][a]['end']==cases[m][b]['end'] for a,b in zip('NLR','NRL')],
            same_full=[cases[o][a]['full']==cases[m][b]['full'] for a,b in zip('NLR','NRL')],
            gap_order=classify(pairs[o]['R-L']['mm'],pairs[m]['R-L']['mm']),
            complete=all(cases[k][a]['complete_clean'] for k in (o,m) for a in 'LR'))
    cross={key:np.sum([z[key] for z in mirrors.values()],axis=0).tolist() for key in ['same_end','same_full']}
    cross['max_abs_delta']=np.max(np.abs([z['registered_delta'] for z in mirrors.values()]),axis=0).tolist()
    for sub in ['all','complete']:
        cross[sub]=count([v['gap_order'] for v in mirrors.values() if sub=='all' or v[sub]],['opposite','same','tie'])
    original=summary['O']['arms'];l=original['L'];base=original['N']
    assert [base['rear'],base['front'],base['full'],l['rear'],l['front'],l['full'],l['rear_cases']['all']['front'],l['rear_cases']['all']['full']]==[14,4,2,0,16,5,8,2]
    support_ok=not any(sum(z['support']['outside']) for s in summary.values() for z in s['arms'].values())
    fixed=[a for a in 'LR' if all(s['arms'][a]['physical_pass'] for s in summary.values())]
    for name,data in [('CASES',cases),('PAIRS',pairs),('SPEED',speeds),('MIRRORS',mirrors)]:x.write(A/(name+'.json'),data)
    x.write(A/'RESULT.json',dict(sides=summary,cross=cross,engineering='PASS' if support_ok and fixed else 'FAIL',
        physical_pass=fixed,support_ok=support_ok,actor_gate='NO-GO',limit=limit,max_error=error,resources=dev.summary(),plan=x.sha(A/'PLAN.json'),**x.identity(),**x.BASE))
if __name__=='__main__':
    with x.locked(),(x.RUNS.parent/'.stage_native_exclusive.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:readout(x.Guard())
        except BaseException:
            x.write(O/f'SCORE_FAIL_{time.time_ns()}.json',dict(error=traceback.format_exc(),**x.identity(),**x.BASE))
            raise
