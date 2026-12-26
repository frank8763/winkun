"""T1137 signed new-minus-old return contrasts, GPU float64. Frozen physical controls only."""
import gzip,math,json,statistics,fcntl
from collections import Counter
import numpy as np
from t1137_io import x,R,O,A,F,H,S,get,run
def sign(v):return int(v>1e-10)-int(v< -1e-10)
def episode(p,dev):
    with gzip.open(p/'ticks.jsonl.gz','rb') as file:z=list(map(json.loads,file))
    ds=list(map(json.loads,(p/'decisions.jsonl').read_text().splitlines()))
    done=x.read(p/'DONE.json')
    m=len(z);assert 600<m==done['steps']<=1800 and done['rows'][5]['k']==6
    ids=z[-1]['contact'];assert bool(ids)==(done['status']=='collision')
    end={('real_circle_obs_0',):'front',('real_circle_obs_1',):'rear',('real_circle_obs_0','real_circle_obs_1'):'both'}.get(tuple(ids),'other') if ids else done['status']
    gaps=np.array([v['gap'] for v in z])*1000
    first=[int(np.argmax(col<50))+1 if np.any(col<50) else None for col in gaps.T]
    mm=gaps.min(0).tolist()
    valid=m==1800 and not ids and end in ('timeout','arrival')
    q=z[599]['qpos'];w,i,j,k=q[3:7]
    a=math.atan2(2*(w*k+i*j),1-2*(k*k+j*j))
    fwd=None
    if m>=700:
        v=z[699]['qpos'];fwd=1000*((v[0]-q[0])*math.cos(a)+(v[1]-q[1])*math.sin(a))
    y=dev.tensor(np.array([u['terms']+[u['reward']] for u in z[600:]])).cumsum(0)
    total=y[-1].tolist()
    assert abs(sum(total[:10])-total[-1])<1e-8 and abs(total[-1]-done['rows'][5]['rtg'])<1e-8
    return dict(steps=m,end=end,contact=ids,first=first,mm=mm,complete_clean=valid,full=valid and min(mm)>=50,
        G=total[-1],terms=total[:10],forward_mm=fwd,censored=[t is None and m<1800 for t in first]),y,ds
def summarize(rows):
    c=Counter()
    for r in rows:
        b,h,n=r['original'],r['hold'],r['natural'];d=r['delta']
        for label,z in [('old',b),('new',h),('natural',n)]:
            c[label+'_'+z['end']]+=1
            if z['full']:c[label+'_full']+=1
            if z['steps']<1800:c[label+'_short']+=1
            for i in range(2):
                if z['first'][i]!=None:c[label+'_below'+str(i)]+=1
                elif z['steps']<1800:c[label+'_censored'+str(i)]+=1
        for label,z in [('old',b),('natural',n)]:
            if z['end']=='rear':
                c[label+'_rear_to_front']+=int(h['end'] in ('front','both'))
                c[label+'_rear_saved']+=int(h['full'])
            c[label+'_lost']+=int(z['full'] and not h['full'])
            c[label+'_added']+=int(not z['contact'] and bool(h['contact']))
            c[label+'_gained']+=int(not z['full'] and h['full'])
        if b['contact'] and not h['contact']:c['removed']+=1
        clean=int(not h['contact'])-int(not b['contact'])
        full=int(h['full'])-int(b['full'])
        for label,direction in [('contact',clean),('full',full),('equal_clean',full if b['complete_clean'] and h['complete_clean'] else 0)]:
            if direction:
                c[label+'_pairs']+=1
                for suffix,val in [('G',d['G']),('common',d['common']),('without_tail_proximity',d['G']-d['tail_terms'][6])]:
                    c[label+'_'+suffix+'_wrong']+=int(sign(val)*direction<0)
                    c[label+'_'+suffix+'_tie']+=int(sign(val)==0)
        if d['forward_mm']!=None:c['forward_'+str(sign(d['forward_mm']))]+=1
        if not b['first'][1] and h['first'][1] and b['steps']==1800:c['new_rear_breach']+=1
        if b['first'][1] and not h['first'][1] and h['steps']==1800:c['removed_rear_breach']+=1
    vals=[r['delta']['forward_mm'] for r in rows if r['delta']['forward_mm']!=None]
    gate=not any(c[s] for s in ('new_rear','new_both','new_other','new_offroad','natural_rear_to_front','natural_added','natural_lost','old_lost','old_added')) and c['natural_rear_saved']>0
    return dict(n=len(rows),counts={k:v for k,v in c.items() if v},engineering=gate,observed_200ms=len(vals),
        forward_median_mm=statistics.median(vals) if vals else None)
def main(g,stack):
    from t1098_fit import Device
    for p in (R.parent/'.stage_gpu.lock',R/'.stage_gpu.lock'):
        fd=stack.enter_context(p.open('rb'));fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    dev=Device(g);stack.enter_context(dev.t.inference_mode())
    assert not (A/'START.json').exists()
    x.write(A/'START.json',dict(plan=x.sha(A/'PLAN.json'),**x.identity(),**x.BASE))
    reg=get('REGISTRATION');frozen=x.read(F)['rows'];prior=x.read(H);support=x.read(S)
    train=dev.tensor(support['train_actions']);assert len(train)==677
    cases={};acts=[];order=[];newsteps=0
    for key,row in sorted(frozen.items()):
        dev.check();n,b=key.split(':');card=reg['cards'][n]
        p,=list((O/'physical').glob('slot*/'+n+'-B'+str(' LR'.index(b))))
        prior_ep=(x.ROOT/row['path']).parent
        z,old,ds=episode(prior_ep,dev);h,new,hs=episode(p,dev)
        assert all(z[k]==prior[n][b][k] for k in ('steps','end','contact','first','mm','full','complete_clean'))
        assert ds[6]['query']==hs[6]['query']==row['original'] and hs[6]['command']['a']==row['candidate']
        newsteps+=h['steps']
        m=min(len(old),len(new));common=(new[m-1]-old[m-1]);total=new[-1]-old[-1];tail=total-common
        d=dict(G=total[-1].item(),common=common[-1].item(),tail=tail[-1].item(),common_terms=common[:10].tolist(),
            tail_terms=tail[:10].tolist(),common_steps=m,extra_steps=len(new)-len(old),
            forward_mm=h['forward_mm']-z['forward_mm'] if m>=100 else None)
        natural={k:prior[n]['N'][k] for k in ('steps','end','contact','first','mm','full')}
        cases[key]=dict(natural=natural,original=z,hold=h,delta=d,side=n[-1],arm=b,width=card['group'],speed=card['speed'],support=[])
        for a in hs:
            acts.append([a['command']['a'],a['query']]);order.append(key)
    assert newsteps==get('cold/RESULT')['steps'] and len(acts)==get('cold/RESULT')['frames']
    out=[]
    for batch in dev.tensor(acts).reshape(-1,2).split(256):
        dev.check();out.append(dev.t.cdist(batch,train,compute_mode='donot_use_mm_for_euclid_dist').amin(1))
    dist=dev.t.cat(out).reshape(-1,2)
    assert dist.max().item()<=support['d_max']
    for key,val in zip(order,dist.tolist()):cases[key]['support'].append(val)
    groups={}
    for r in cases.values():
        a=r['side']+r['arm']
        for k in ['all',*a,a,r['width'],'V'+str(r['speed']),a+'_'+r['width'],a+'_V'+str(r['speed'])]:
            groups.setdefault(k,[]).append(r)
    profiles={k:summarize(v) for k,v in groups.items()}
    passed={b:all(profiles[s+b]['engineering'] for s in 'OM') for b in 'LR'}
    x.write(A/'CASES.json',cases)
    x.write(A/'RESULT.json',dict(start=x.sha(A/'START.json'),cases=x.sha(A/'CASES.json'),profiles=profiles,engineering=passed,
        support_max=dist.max(0).values.tolist(),queries=len(acts),new_steps=newsteps,resources=dev.summary(),physics_added=0,**x.identity(),**x.BASE))
    print('primary',passed,profiles['all'],dev.dev)
if __name__=='__main__':run(main)
