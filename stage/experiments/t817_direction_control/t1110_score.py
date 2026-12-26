"""First divergence at 1.2 s. Paired constant continuation policy. Analysis only."""
import numpy as np,json,math,gzip,collections,traceback,time,itertools,statistics
from pathlib import Path
from t1098_fit import Device
import t1091_r1_exporter as x
S=x.RUNS/'t1110_natural';O=S/'analysis';H=x.RUNS/'t1098_readout/preflight/support_contract.json'
def main(g):
    reg=x.read(S/'REGISTRATION.json');cold=x.read(S/'cold/RESULT.json')
    assert cold['status']=='PASS' and cold['episodes']==160
    refs=[S/'REGISTRATION.json',S/'cold/AUTH.json',S/'cold/RESULT.json',H,x.DOC/'T1110_NATURAL_PROTOCOL.md',Path(__file__).resolve(),x.HERE/'t1098_fit.py']
    O.mkdir()
    x.write(O/'PLAN.json',dict(inputs={str(f.relative_to(x.ROOT)):x.sha(f) for f in refs},**x.identity(),**x.BASE))
    V=Device(g);t=V.t
    support=x.read(H);train=V.tensor(support['train_actions']);dmax=support['d_max']
    a={};pairs={};cmd=[];seen=collections.defaultdict(set);me=0.
    for i,name in enumerate(sorted(reg['cards'])):
        V.check()
        mat=[];obs=[]
        for b in range(5):
            lab=f'{name}-B{b}'
            root=S/'physical'/f'slot{i%16}'/lab
            ds=list(map(json.loads,(root/'decisions.jsonl').read_text().splitlines()))
            cmd.extend([[d['command']['a'],d['query']] for d in ds])
            with gzip.open(root/'ticks.jsonl.gz','rt') as f:tt=list(map(json.loads,f))
            done=x.read(root/'DONE.json')
            n=len(tt)
            if n<=600:
                a[lab]=dict(reached=False,steps=n,status=done['status'],contact=tt[-1]['contact']);continue
            h=ds[6];obs.append(h['observation_hash'])
            r=done['rows'][5]
            assert r['step']==600 and all(d['command']['source']=='frozen' for d in ds[7:])
            seen[(obs[-1],h['action_hash'])].add(x.digest(r))
            gaps=np.array([z['gap'] for z in tt])*1000
            outcome={('real_circle_obs_1',):'rear',('real_circle_obs_0',):'front',():'timeout'}[tuple(tt[-1]['contact'])]
            assert (outcome=='timeout')==(done['status']=='timeout')
            comp=np.asarray([z['terms'] for z in tt[600:]])
            mat.append(np.pad(comp,((0,1200-len(comp)),(0,0))))
            a[lab]=dict(reached=True,steps=n,outcome=outcome,rtg=r['rtg'],prior=bool(gaps[:600].min()<50),mins=gaps.min(0).tolist(),
                short_hit=bool(r['r1']['collision']),short_safe=bool(n>=900 and not r['r1']['collision'] and gaps[600:900].min()>=50),
                short_full=r['r1']['window_complete'],safe=bool(outcome=='timeout' and gaps.min()>=50),action=h['command']['a'],
                remaining_mm=gaps[600:].min(0).tolist(),first_below=next((j+1 for j,y in enumerate(gaps.min(1)) if y<50),None))
        if not mat:continue
        assert len(mat)==5 and len(set(obs))==1
        X=V.tensor(np.stack(mat))
        c=X.cumsum(1).cpu().numpy();worst=X[:,:,6].min(1).values.cpu().numpy()
        for b in range(5):
            r=a[f'{name}-B{b}']
            me=max(me,abs(float(c[b,-1].sum())-r['rtg']))
            r['components']=c[b,-1].tolist()
        for j,k in itertools.combinations(range(5),2):
            l,r=[a[f'{name}-B{z}'] for z in [j,k]]
            n=min(l['steps'],r['steps'])-600
            delta=c[j,-1]-c[k,-1];common=c[j,n-1]-c[k,n-1]
            raw=l['rtg']-r['rtg'];once=float(raw-delta[6]+worst[j]-worst[k])
            kind='reference' if not j else ('steer' if k-j==1 and j%2 else 'drive' if k-j==2 else 'both')
            pairs[f'{name}:{j}-{k}']=dict(kind=kind,raw=raw,no_tail=float(raw-delta[6]+common[6]),once=once,no_stall=float(once-delta[9]),
              alive=int(l['outcome']=='timeout')-int(r['outcome']=='timeout'),safe=int(l['safe'])-int(r['safe']),
              short_alive=int(r['short_hit'])-int(l['short_hit']),short_safe=int(l['short_safe'])-int(r['short_safe']))
    assert len(a)==160 and me<1e-8
    D=[]
    for u in V.tensor(cmd).reshape(-1,2).split(512):
        V.check()
        D.append(t.cdist(u,train,compute_mode='donot_use_mm_for_euclid_dist').min(1).values.cpu().numpy())
    d=np.concatenate(D).reshape(-1,2)
    assert len(d)==cold['frames']
    result=dict(frames=len(d),outside=(d>dmax).sum(0).tolist(),max_dist=d.max(0).tolist(),d_max=dmax,distinct=len(seen),
          conflicts=sum(len(v)>1 for v in seen.values()),max_error=me,preterminal=sum(not z['reached'] for z in a.values()))
    x.write(O/'CASES.json',a);x.write(O/'PAIRS.json',pairs)
    def stats(rs):
        def block(label):
            diff=[p for p in rs if p[label]]
            def count(k):
                z=[p[label]*p[k] for p in diff]
                return [sum(v>1e-10 for v in z),sum(abs(v)<=1e-10 for v in z),sum(v< -1e-10 for v in z)]
            return dict(n=len(diff),short_same_direction=sum(p['short_'+label]==p[label] for p in diff),
                       **{k:count(k) for k in ['raw','no_tail','once','no_stall']})
        return dict(n=len(rs),alive=block('alive'),safe=block('safe'))
    result['groups']={k:stats([p for p in pairs.values() if k=='all' or (k=='fixed' and p['kind']!='reference') or p['kind']==k]) for k in ['all','fixed','drive','steer','both','reference']}
    arms={};names=sorted(reg['cards'])
    for b in range(5):
        z=[(a[f'{n}-B0'],a[f'{n}-B{b}']) for n in names if a[f'{n}-B{b}']['reached']]
        rs=[r for _,r in z]
        arms[b]=dict(n=len(z),front=sum(r['outcome']=='front' for r in rs),rear=sum(r['outcome']=='rear' for r in rs),timeout=sum(r['outcome']=='timeout' for r in rs),
          prior=sum(r['prior'] for r in rs),safe=sum(r['safe'] for r in rs),short_hit=sum(r['short_hit'] for r in rs),short_safe=sum(r['short_safe'] for r in rs),
          later_failure=sum(r['short_safe'] and not r['safe'] and not r['prior'] for r in rs),short_incomplete=sum(not r['short_full'] for r in rs),
          rear_to_safe=sum(p['outcome']=='rear' and r['safe'] for p,r in z),new_contact=sum(p['outcome']=='timeout' and r['outcome']!='timeout' for p,r in z),
          lost=sum(p['safe'] and not r['safe'] for p,r in z),minimum_mm=min(min(r['mins']) for r in rs),median_mm=statistics.median(min(r['mins']) for r in rs))
    result['arms']=arms
    result['cross']={}
    for group,idx in [('all',0),('fixed',1)]:
        counts=collections.Counter();sets={}
        for slow in names[::2]:
            fast=slow[:-1]+'1'
            if not (a[slow+'-B0']['reached'] and a[fast+'-B0']['reached']):continue
            left,right=[[j for j in range(idx,5) if a[f'{n}-B{j}']['safe']] for n in (slow,fast)]
            sets[slow[:-3]]=[left,right]
            counts['unique_swap']+=int(len(left)==len(right)==1 and left!=right)
            counts['unique_same']+=int(len(left)==len(right)==1 and left==right)
            counts['no_safe_both']+=int(not left and not right)
            for j,k in itertools.combinations(range(idx,5),2):
                u,v=[pairs[f'{n}:{j}-{k}'] for n in (slow,fast)]
                for label in ['raw','alive','safe']:
                    val,other=u[label],v[label]
                    tag='tie' if min(abs(val),abs(other))<=1e-10 else 'flip' if val*other<0 else 'same'
                    counts[label+'_'+tag]+=1
        result['cross'][group]=dict(counts=dict(counts),safe_sets=sets)
    result['engineering']='NOT_ESTIMABLE' if not arms[0]['rear'] or not arms[0]['safe'] else ('PASS' if
        not any(result['outside']) and not result['conflicts'] and not result['preterminal'] and all(result['groups']['all'][k]['n'] for k in ('alive','safe')) and
        any(not u['rear'] and not u['new_contact'] and not u['lost'] and u['rear_to_safe'] for u in list(arms.values())[1:]) else 'FAIL')
    x.write(O/'RESULT.json',dict(**result,resources=V.summary(),**x.identity(),**x.BASE))
    print(result['groups']['all'],result['outside'],result['engineering'])
if __name__=='__main__':
    with x.locked():
        try:main(x.Guard())
        except Exception:
            if O.is_dir():x.write(O/f'FAIL_{time.time_ns()}.json',dict(trace=traceback.format_exc()))
            raise
