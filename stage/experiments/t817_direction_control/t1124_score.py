"""T1124: compare fixed sequences, keeping the original return and the observation horizon separate."""
import json,gzip,math,time,traceback,statistics as stat
from pathlib import Path
import numpy as np
import t1091_r1_exporter as x
from t1098_fit import Device
from t1123_entry import events, pair_ok
S=x.RUNS/'t1111_early'
O=x.RUNS/'t1124_two'
A=O/'analysis'
U=x.DOC/'T1124_TWO_AUTH.json'
support=x.RUNS/'t1098_readout/preflight/support_contract.json'
arms=['B0','B4','H','R']
comparisons=[('H','B0',400),('R','B0',400),('H','B4',500),('R','B4',500),('R','H',600)]

def episode(i,n,b):
    p=[S,S,O,O][b]/'physical'/f'slot{i%16}'/f'{n}-B{[0,4,0,1][b]}'
    with gzip.open(p/'ticks.jsonl.gz','rt') as stream:tt=list(map(json.loads,stream))
    ds=list(map(json.loads,(p/'decisions.jsonl').read_text().splitlines()))
    return tt,ds,x.read(p/'DONE.json')

def arm_summary(cases,arm,names):
    def total(test):return sum(bool(test(cases[n][arm])) for n in names)
    return dict(n=len(names),front=total(lambda z:z['hit']==0),rear=total(lambda z:z['hit']==1),
       timeout=total(lambda z:z['status']=='timeout'),arrival=total(lambda z:z['status']=='arrival'),
       offroad=total(lambda z:z['status']=='offroad'),truncated_by_contact=total(lambda z:z['hit'] is not None and z['steps']<1800),
       missing=total(lambda z:z['status']=='running'),full50=total(lambda z:z['full50']),
       aligned=total(lambda z:z['aligned']),tail=total(lambda z:z['observed_to_tail']),
       breach=[total(lambda z:z['first'][j] is not None) for j in (0,1)],
       median_min_mm=[stat.median(cases[n][arm]['mins'][j] for n in names) for j in (0,1)],
       median_first_ms=[stat.median(a) if (a:=[2*cases[n][arm]['first'][j] for n in names if cases[n][arm]['first'][j]]) else None for j in (0,1)],
       front_first=total(lambda z:z['first'][0]!=None and (not z['first'][1] or z['first'][0]<z['first'][1])),
       rear_first=total(lambda z:z['first'][1]!=None and (not z['first'][0] or z['first'][1]<z['first'][0])),
       both_breach=total(lambda z:all(z['first'])))

def signs(values):
    return [sum(v>1e-10 for v in values),sum(abs(v)<=1e-10 for v in values),sum(v< -1e-10 for v in values)]

def main(g):
    reg=x.read(O/'REGISTRATION.json')
    cold=x.read(O/'cold/RESULT.json')
    assert cold['status']=='PASS' and cold['episodes']==64 and cold['physics_added']==0
    assert reg['reward_terms'][6]=='proximity'
    pre=x.read(U)
    for d in (pre['pins'],reg['sources'],x.read(O/'cold/AUTH.json')['pins']):
        for path,sha in d.items():
            g.check()
            assert x.sha(x.ROOT/path)==sha,path
    assert reg['cards']==pre['cards']==x.read(S/'REGISTRATION.json')['cards']
    cards=reg['cards']; names=sorted(cards)
    assert all(x.partition(c['layout'])=='TRAIN' for c in cards.values()) and len(names)==32
    entry=x.read(x.RUNS/'t1123_entry/ENTRY.json')['cards']
    contract=x.read(support)
    limit=contract['d_max']
    assert limit==.0618029965255788 and len(contract['train_actions'])==677
    A.mkdir()
    refs=[U,O/'REGISTRATION.json',O/'cold/RESULT.json',O/'cold/AUTH.json',support,x.HERE/'t1123_entry.py',x.HERE/'t1098_fit.py',Path(__file__).resolve(),x.HERE/'t1124_independent.py']
    x.write(A/'PLAN.json',dict(inputs={str(p.relative_to(x.ROOT)):x.sha(p) for p in refs},**x.identity(),**x.BASE))
    dev=Device(g)
    train=dev.tensor(contract['train_actions'])
    actions=[];sources=[];cases={};pairs={};error=0.
    for i,name in enumerate(names):
        dev.check()
        c=cards[name]
        assert entry[name]['passed']
        episodes=[episode(i,name,b) for b in range(4)]
        res=cases[name]={}
        matrix=np.zeros((4,1400,10),dtype=np.float64)
        for b,(tt,ds,done) in enumerate(episodes):
            dev.check()
            end=len(tt)
            assert end==done['steps'] and end>400
            assert len(ds)==math.ceil(end/100)
            assert done['status']==tt[-1]['status']
            a=arms[b]
            if done['status'] in ('timeout','collision'):
                ev=events(c,tt,entry[name]['meeting_step'])
            else:
                assert done['status'] in ('offroad','arrival') and not tt[-1]['contact']
                gaps=np.array([z['gap'] for z in tt])*1000
                meet=entry[name]['meeting_step']
                ev=dict(hit=None,steps=end,mins=gaps.min(0).tolist(),full50=False,meeting_step=meet,aligned=end>=meet,observed_to_tail=end>=meet+300,
                    first=[next((j for j,v in enumerate(col,1) if v<50),None) for col in gaps.T])
            res[a]=dict(**ev,status=done['status'],G401=done['rows'][3]['rtg'],G601=done['rows'][5]['rtg'] if end>600 else None,
                 k4=[ds[4]['observation_hash'],ds[4]['action_hash']],short_safe=end>=700 and min(min(z['gap']) for z in tt[400:700])>=.05 and not tt[699]['contact'])
            matrix[b,:end-400,:]=[z['terms'] for z in tt[400:]]
            actions.extend([[d['command']['a'],d['query']] for d in ds])
            sources.extend([(name,a,j) for j in range(len(ds))])
        dev.check()
        acc=dev.tensor(matrix).cumsum(1).cpu().numpy()
        for b,a in enumerate(arms):
            res[a]['components']=acc[b,-1].tolist()
            error=max(error,abs(sum(res[a]['components'])-res[a]['G401']))
        assert res['H']['k4']==res['R']['k4']==res['B4']['k4']
        pairs[name]={}
        for left,right,cut in comparisons:
            p,q=map(arms.index,[left,right])
            lt,ld,_=episodes[p];rt,rd,_=episodes[q]
            assert lt[:cut]==rt[:cut] and ld[:cut//100]==rd[:cut//100]
            end=min(len(lt),len(rt))
            if end>cut:
                assert ld[cut//100]['frame']==rd[cut//100]['frame'] and ld[cut//100]['query']==rd[cut//100]['query']
            k=next((j for j,(d,e) in enumerate(zip(ld,rd)) if d['command']['a']!=e['command']['a']),None)
            first=next((j for j,(d,e) in enumerate(zip(lt,rt),1) if d['entered']!=e['entered']),None)
            assert first==(None if k is None else 100*k+1)
            assert first is None or first>cut
            f,r=res[left],res[right]
            diff=acc[p,-1]-acc[q,-1]
            shared=acc[p,end-401]-acc[q,end-401]
            tail=diff-shared
            delta=f['G401']-r['G401']
            delta601=f['G601']-r['G601'] if cut==600 and end>600 else None
            if delta601 is not None:error=max(error,abs(delta601-delta))
            pairs[name][left+'-'+right]=dict(common_steps=end-400,tail_steps=len(lt)-len(rt),first_k=k,first_step=first,
              fork_reached=end>cut,G=delta,G601=delta601,common=float(shared.sum()),tail=float(tail.sum()),
              common_proximity=float(shared[6]),tail_proximity=float(tail[6]),without_tail_proximity=delta-float(tail[6]),
              unhit=int(f['hit'] is None)-int(r['hit'] is None),safe=int(f['full50'])-int(r['full50']))
    assert error<1e-8
    dist=[]
    for u in dev.tensor(actions).reshape(-1,2).split(256):
        dev.check()
        dist.append(dev.t.cdist(u,train,compute_mode='donot_use_mm_for_euclid_dist').min(1).values.cpu().numpy())
    d=np.concatenate(dist).reshape(-1,2)
    support_summary={}
    for a in arms:
        idx=[j for j,(_,b,_) in enumerate(sources) if b==a]
        support_summary[a]=dict(n=len(idx),max_dist=d[idx].max(0).tolist(),outside=(d[idx]>limit).sum(0).tolist())
    assert sum(support_summary[a]['n'] for a in ['H','R'])==cold['frames']
    over=[dict(name=n,arm=a,k=k,dist=d[j].tolist()) for j,(n,a,k) in enumerate(sources) if any(d[j]>limit)]
    for j,(n,a,k) in enumerate(sources):cases[n][a].setdefault('support',[]).append(d[j].tolist())
    block={};rear=[n for n in names if cases[n]['B0']['hit']==1]
    assert len(rear)==14 and sum(cases[n]['B0']['full50'] for n in names)==2
    groups={'all':rear,'narrow':[n for n in rear if cards[n]['group']=='narrow'],'wide':[n for n in rear if cards[n]['group']=='wide'],
            'slow':[n for n in rear if cards[n]['speed']==0],'fast':[n for n in rear if cards[n]['speed']==1]}
    for a in arms:
        b=block[a]=arm_summary(cases,a,names)
        b['original_rear']={label:arm_summary(cases,a,ns) for label,ns in groups.items()}
        for ref in ('B0','B4'):
            b[ref]=dict(retained=sum(cases[n][ref]['full50'] and cases[n][a]['full50'] for n in names),
                lost=[n for n in names if cases[n][ref]['full50'] and not cases[n][a]['full50']],
                new_contact=[n for n in names if cases[n][ref]['hit'] is None and cases[n][a]['hit']!=None])
        b['passed']=a in ('H','R') and not (b['rear'] or b['offroad'] or b['missing'] or b['original_rear']['all']['front'] or b['B0']['lost'] or b['B0']['new_contact']) and bool(b['original_rear']['all']['full50'])
    counts={}
    for l,r,cut in comparisons:
        key=l+'-'+r
        rows=[v[key] for v in pairs.values()]
        z=counts[key]=dict(reached=sum(rr['fork_reached'] for rr in rows),on_time=sum(rr['first_step']==cut+1 for rr in rows),
            not_distinct=sum(rr['first_step'] is None for rr in rows))
        for label in ('unhit','safe'):
            subset=[v for v in rows if v[label]]
            z[label]={h:signs([p[label]*p[h] for p in subset]) for h in ('G','common','tail','tail_proximity','without_tail_proximity')}
            z[label]['n']=len(subset)
    swaps={}
    for label,opts in [('all',arms),('new',arms[2:])]:
        sets={}
        for slow in names[::2]:
            fast=slow[:-1]+'1'
            assert pair_ok(cards[slow],cards[fast])
            sets[slow[:-3]]=[[a for a in opts if cases[n][a]['full50']] for n in [slow,fast]]
        assert len(sets)==16
        swaps[label]=dict(unique_swap=sum(len(l)==len(r)==1 and l!=r for l,r in sets.values()),
           unique_same=sum(len(l)==len(r)==1 and l==r for l,r in sets.values()),neither=sum(not l and not r for l,r in sets.values()),sets=sets)
    cross=[(pairs[n]['R-H']['G'],pairs[n[:-1]+'1']['R-H']['G']) for n in names[::2]]
    x.write(A/'CASES.json',cases)
    x.write(A/'PAIRS.json',pairs)
    x.write(A/'RESULT.json',dict(arms=block,returns=counts,swaps=swaps,d_max=limit,support=support_summary,outside=over,
         max_error=error,G_reversals_R_H=sum(u*v<0 and min(abs(u),abs(v))>1e-10 for u,v in cross),
         G_ties_R_H=sum(min(abs(u),abs(v))<=1e-10 for u,v in cross),actor_gate='NO-GO',new_physics=cold['steps'],
         engineering='PASS' if not over and any(b['passed'] for b in block.values()) else 'FAIL',resources=dev.summary(),**x.identity(),**x.BASE))
if __name__=='__main__':
    with x.locked():
        try:main(x.Guard())
        except BaseException:
            x.write(O/f'SCORE_ERROR_{time.time_ns()}.json',dict(error=traceback.format_exc(),**x.identity(),**x.BASE))
            raise
