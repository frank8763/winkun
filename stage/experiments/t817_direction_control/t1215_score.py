"""T1215 post-seal scoring. Separate scalar and array derivations."""
from t1178_control import *
from t1165_compare import match
import numpy as np, math, itertools
BASEQ=R/'t1196_remainder_event'
CLOCK=R/'t1194_four_arm_clock'
RISK=R/'t1212_train_first_alert'
INDEX=R/'t1213r2_q_order_audit'
def sign(x):return int(x>1e-10)-int(x< -1e-10)
def same(x,y):return sign(x)*sign(y)==1
def check_close(x,y):assert np.max(abs(np.asarray(x)-np.asarray(y)))<=1e-9
def scalar(z,p,q,clk,blocks):
    vals={};risk={}
    for n,u in p['arms'].items():
        a=clk['arms'][n];t=z['terminal'][n];v=q['arms'][n]
        assert a['clock'][0]+500==t[1] and a['event']==t[2]
        check_close(math.fsum(a['ten']),t[6])
        truth=a['rows'][0]
        vals[n]=a['ten']+[math.fsum(truth[:2]),math.fsum(truth[2:10]),t[6]]
        eligible=[j for j in (5,6) if z['windows'][n+':'+str(j)][0][2][1]=='rear']
        entered=min(eligible,default=0)
        alerts=[j for j,r in [(5,u),(6,v)] if r['h300']['event']=='rear']
        risk[n]=[entered,entered in alerts,z['first'][n][6]=='on_time']
    pairs={};inter={}
    def sub(x,y):return [float(b-a) for a,b in zip(x,y,strict=True)]
    for k,ns in blocks.items():
        for i,j in itertools.combinations(range(4),2):
            pairs[f'{k}:{i}{j}']=sub(vals[ns[i]],vals[ns[j]])
        inter[k]=sub(pairs[k+':01'],pairs[k+':23'])
    return pairs,inter,risk
def vector(z,p,q,clk,blocks):
    import torch as t
    ns=sorted(p['arms']);ix={n:i for i,n in enumerate(ns)}
    a=[clk['arms'][n] for n in ns]
    labels=[z['terminal'][n] for n in ns]
    T=np.array([u[1] for u in labels])
    role=np.array([u[2] for u in labels])
    assert all(u['clock'][0]+500==v[1] and u['event']==v[2] for u,v in zip(a,labels))
    ten=t.tensor([u['ten'] for u in a],dtype=t.float64,device='cuda')
    tail=t.tensor([u['rows'][0][13]+u['rows'][0][14] for u in a],dtype=t.float64,device='cuda')
    table=t.cat((ten,t.stack((ten[:,0]-tail,tail,ten.sum(1)),1)),1)
    check_close(table[:,-1].cpu().numpy(),[u[6] for u in labels])
    sel=t.tensor([[ix[n] for n in v] for v in blocks.values()],device='cuda')
    D=t.tensor([[-1,1,0,0],[-1,0,1,0],[-1,0,0,1],[0,-1,1,0],[0,-1,0,1],[0,0,-1,1],[1,-1,-1,1]],device='cuda',dtype=t.float64)
    b=(D@table[sel]).tolist()
    pairs={k+':'+s:v[j] for k,v in zip(blocks,b) for j,s in enumerate(('01','02','03','12','13','23'))}
    inter={k:v[-1] for k,v in zip(blocks,b)}
    first=np.where(role=='rear',np.where(T<=800,5,6),0)
    v=np.array([[[x['arms'][n]['h300'][a] for a in ('front','rear')] for x in (p,q)] for n in ns])
    alarm=(v.sum(2)>=5)&(v[:,:,1]>v[:,:,0])
    timely=((first[:,None]==[5,6])&alarm).any(1)
    risk={n:[int(first[i]),bool(timely[i]),bool(first[i] and z['probability'][n+':'+str(first[i])][1]==2)] for i,n in enumerate(ns)}
    return pairs,inter,risk
def calibration(seq,ind):
    if not seq:return dict(n=0,brier=None,ece=None)
    if ind:
        err=[(p,p-int(y)) for p,y in seq]
        mse=math.fsum(d*d for _,d in err)
        gap=sum(abs(math.fsum(d for p,d in err if min(9,int(10*p))==j)) for j in range(10))
    else:
        p,y=np.array(seq).T
        e=p-y;mse=float(e@e);gap=float(abs(np.bincount(np.minimum((p*10).astype(int),9),weights=e)).sum())
    return dict(n=len(seq),brier=mse/len(seq),ece=gap/len(seq))
def score(role,out):
    ind=role=='INDEPENDENT'
    seal=load(out/'CHECK.json')
    assert seal['status']=='BOTH_LOCKED' and not seal['labels_read']
    verify(seal['snapshot']);assert seal['wall_ns']<load(out/(role+'_START.json'))['wall_ns']
    if ind:assert not (out/'MAIN_START.json').exists()
    else:assert (out/'INDEPENDENT.json').exists()
    a='COLD' if ind else 'MAIN'
    p,q=[load(out/(a+str(k)+'.json'))['pred'] for k in (5,6)]
    src=load(out/'REGISTRATION.json')['source']
    blocks=src['blocks']
    # Only now parse any outcome-bearing document.
    z,clk,old=[load(d/(role+'.json'))['findings'] for d in (RISK,CLOCK,BASEQ)]
    g=load(BASEQ/'RESULT.json')
    prior=load(INDEX/'RESULT.json')['summary']
    truth,inter,alert=(scalar if ind else vector)(z,p,q,clk,blocks)
    assert len(truth)==858 and len(inter)==143
    rows={};progress=[];diagnostics={}
    for folder,values in [('pairs',truth),('inter',inter)]:
        dst={}
        for k,v in values.items():
            r=old[folder][k];x=p[folder][k]
            G=v[-1];before=r['q'][3];after=x[-1]
            check_close([v[0],v[1],v[5],G],[r['truth'][0],r['truth'][1],r['truth'][3],r['G']])
            check_close([sum(x[:10]),x[10]+x[11],v[10]+v[11]],[after,x[0],v[0]])
            base=[r['terms'][j] for j in (0,1,3,5)]
            residual=[b-a for a,b in zip(base,r['truth'])]
            if folder=='pairs' and not same(before,G) and max(range(4),key=lambda j:abs(residual[j]))==0:progress.append(k)
            pred=[x[0],x[1],sum(x[j] for j in (2,3,4,6,7,8,9)),x[5]]
            dp=x[0]-base[0]
            dst[k]=dict(truth=v,pred=x,old=before,old4=base,new4=pred,old_exactP=r['exactP'][3],
                        exactP=after+v[0]-x[0],P_only=before+dp,nonP_only=after-dp,
                        before=same(G,before),correct=same(G,after),G=G,Q=after)
        rows[folder]=dst
    pairs=rows['pairs']
    assert len(progress)==35 and sorted(progress)==sorted(r['pair'] for r in prior['dominant_error']['wrong_pairs'] if r['dominant']=='progress')
    seven=sorted(g['seven']);remain=[k for k in seven if not same(pairs[k]['G'],pairs[k]['old_exactP'])]
    assert len(remain)==1
    groups=dict(g['groups'])
    groups.update(total=sorted(pairs),steer=groups['all'],progress35=sorted(progress),
        residual1=remain,seven=seven,other279=sorted(set(groups['all'])-set(seven)),
        drive=sorted(k for k in pairs if k.endswith(('02','13'))),
        diagonal=sorted(k for k in pairs if k.endswith(('03','12'))),
        old818=sorted(k for k,v in pairs.items() if v['before']),F0035=['T1097-F0035-V0:0:23'])
    for tag,keys in groups.items():
        vals=[pairs[k] for k in keys]
        diagnostics[tag]=dict(n=len(keys),old=sum(v['before'] for v in vals),correct=sum(v['correct'] for v in vals),
            fixed=sorted(k for k in keys if not pairs[k]['before'] and pairs[k]['correct']),
            lost=sorted(k for k in keys if pairs[k]['before'] and not pairs[k]['correct']),
            ties=sum(sign(v['Q'])==0 for v in vals),
            **{j:sum(same(v['G'],v[j]) for v in vals) for j in ('P_only','nonP_only','exactP','old_exactP')})
    assert [diagnostics[x]['old'] for x in ['total','steer','drive','diagonal','seven','focus_persistent']]==[818,248,285,285,2,3]
    assert len(groups['old818'])==818
    flips=[];fake=[];speed={}
    for k in blocks:
        l,h=[pairs[k+':'+e] for e in ['01','23']]
        if not same(l['G'],h['G']):flips.append([k,l['correct'] and h['correct']])
        elif sign(l['Q'])*sign(h['Q'])==-1:fake.append(k)
    assert len(flips)==23
    for tag in ['V1','V2']:
        for change in [True,False]:
            results=[]
            for k,v in pairs.items():
                if '-'+tag+':' not in k:continue
                b=pairs[k.replace('-'+tag+':','-V0:')]
                if same(v['G'],b['G'])!=change:results.append(v['correct'] and b['correct'])
            speed[tag+('_flip' if change else '_same')]=[sum(results),len(results)]
    def metric(x,y):
        d=np.subtract(x,y)
        return dict(correct=sum(same(a,b) for a,b in zip(x,y)),mae=float(abs(d).mean()),rmse=float(np.mean(d*d)**.5))
    steer=[pairs[k] for k in groups['steer']]
    metrics={label:metric([u['pred'][i] for u in steer],[u['truth'][i] for u in steer]) for i,label in
             [(0,'P'),(1,'heading'),(5,'collision'),(10,'head'),(11,'tail'),(12,'Q')]}
    metrics['oldP']=metric([u['old4'][0] for u in steer],[u['truth'][0] for u in steer])
    risk={};scopes={};cal={}
    for n,al in alert.items():
        t=z['terminal'][n];end=t[1];event=t[2]
        status=('last' if end==900 else 'early') if event=='rear' else event
        first=al[0];assert first== (z['first'][n][0] or 0)
        record=dict(group=status,end=end,event=event,first=first,timely=al[1],old_timely=al[2],below50=t[3])
        for k,pred in [(5,p),(6,q)]:
            a0=pred['arms'][n];h=a0['h400' if k==5 else 'h300']
            T=end-100*k
            expected=[T if event==label else 0 for label in ('front','rear')]
            seen=[x if x<=T else 0 for x in h['per_role']]
            exact=h['event']==event and h['first']==max(expected)
            record[str(k)]=dict(first=h['first'],event=h['event'],expected=expected,seen=seen,exact=exact,
                both=seen==expected,rear_clock=seen[1]==expected[1],after_end=h['first']>T,
                p=h['p'],votes=[h['front'],h['rear']],last_rear_mm=[1000*v[1] for v in a0['last']],
                h300=a0['h300'])
        risk[n]=record
    for k in ['5','6']:
        for sub in ['full','early','known']:
            s=[];base=[]
            for n,u in risk.items():
                key=n+':'+k
                h=z['windows'][key][0][2]
                if h[1]=='censored' or (sub=='full' and not h[3]) or (sub=='early' and h[3]):continue
                y=h[1]!='none'
                s.append((u[k]['h300']['p'],y));base.append((z['probability'][key][4],y))
            cal[k+'/'+sub]=dict(candidate=calibration(s,ind),old=calibration(base,ind))
        for group in ('last','early','none','front','all'):
            sub={n:u[k] for n,u in risk.items() if group=='all' or u['group']==group}
            scopes[k+'/'+group]=dict(n=len(sub),exact=sum(v['exact'] for v in sub.values()),
                both=sum(v['both'] for v in sub.values()),rear_clock=sum(v['rear_clock'] for v in sub.values()),
                rear_alarm=sum(v['event']=='rear' for v in sub.values()),prefix_rear=sum(bool(v['seen'][1]) for v in sub.values()),
                failed=sorted(n for n,v in sub.items() if not v['exact'] or not v['both']))
    assert [scopes['6/'+g]['n'] for g in ['last','early','none','front']]==[5,144,379,44]
    timely=dict(n=sum(bool(u['first']) for u in risk.values()),old=sum(u['old_timely'] for u in risk.values()),
        new=sum(u['timely'] for u in risk.values()),lost=sorted(n for n,u in risk.items() if u['old_timely'] and not u['timely']),
        fixed=sorted(n for n,u in risk.items() if not u['old_timely'] and u['timely']),
        failed=sorted(n for n,u in risk.items() if u['first'] and not u['timely']))
    assert timely['old']==140 and timely['n']==149
    b='T1097-F0062-V1:31'
    gates={key:diagnostics[key]['correct']>=m for key,m in [('total',816),('steer',272),('diagonal',285),('drive',285)]}
    for key in ('focus','focus_persistent','F0035','progress35','seven','residual1','old818','protected242','correct','prior_correct'):
        gates[key]=diagnostics[key]['correct']==diagnostics[key]['n']
    gates.update(timely=timely['new']>=.95*timely['n'] and not timely['lost'],
        last5=scopes['6/last']['exact']==5,early144=scopes['6/early']['exact']==144,
        negatives=scopes['6/none']['exact']==379,competition=scopes['6/front']['prefix_rear']==0,
        clocks=all(scopes[k+'/all']['exact']==scopes[k+'/all']['both']==572 for k in ('5','6')),
        reversals=all(v for _,v in flips),no_false=not fake,speed=all(x==y and y>0 for x,y in speed.values()),
        progress=metrics['P']['correct']>252,continuation=metrics['tail']['correct']>218,
        seven_posthoc=diagnostics['seven']['exactP']==7,other279=diagnostics['other279']['exactP']==279,
        B1128_high=same(pairs[b+':23']['truth'][5],pairs[b+':23']['pred'][5]),
        B1128_inter=same(rows['inter'][b]['truth'][5],rows['inter'][b]['pred'][5]),
        folds=all(diagnostics['fold'+str(i)]['old']<=diagnostics['fold'+str(i)]['correct'] for i in range(5)))
    findings=dict(**rows,risk=risk,groups=diagnostics,metrics=metrics,scopes=scopes,calibration=cal,
        timely=timely,flips=flips,fake=sorted(fake),speed=speed,remaining=remain,progress35=sorted(progress),
        seven=seven,gates=gates,local_all=all(gates.values()))
    finish(out,role,'SCORED_AFTER_DUAL_SEAL',gate=sha(out/'CHECK.json'),read_other=False,findings=findings)
