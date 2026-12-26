"""All groups, including regressions and interaction tables. No prediction or filtering here."""
from t1178_control import *
from t1165_compare import match
import math,numpy as np,statistics
def s(x):return int(x>1e-10)-int(x< -1.e-10)
def errors(v):
    a=np.array(v)
    return dict(n=len(v),mae=float(abs(a).mean()),rmse=float(np.sqrt((a*a).mean())),max=float(abs(a).max()))
def run():
    out=start('RESULT');a=load(out/'INDEPENDENT.json');b=load(out/'MAIN.json')
    assert not a['read_main'] and a['wall_ns']<load(out/'MAIN_START.json')['wall_ns']
    stat=dict(exact=0,numeric=0,max_error=0.,independent=sha(out/'INDEPENDENT.json'),main=sha(out/'MAIN.json'))
    for f,n in [(a,'COLD'),(b,'CUDA')]:
        p=out/(n+'_VALUE.json')
        assert sha(p)==f['forecast'] and load(p)==f['findings']['plans']
    match(a['findings'],b['findings'],stat)
    r=b['findings']['rows'];plans=b['findings']['plans']
    assert len(r)==572 and sum(v[0] for v in r.values())==482808
    risk={};motion={};tails={}
    for t in ['5','6']:
        groups={};failed={};rear_errors=[]
        for tag,event,full in [('last','rear',True),('early','rear',False),('none','none',True),('front','front',False)]:
            selected=[n for n,(end,c,w) in r.items() if c==event and (end==900)==full]
            assert len(selected)==dict(last=5,early=144,none=379,front=44)[tag]
            wrong=[];role=[];negative=[];miss=[];early=[];competing=[]
            for n in selected:
                end,label,w=r[n];e=w[t];j=end-100*int(t)
                f,h=e['first'];expected=j if label=='rear' else 0
                if h!=expected:wrong.append(n)
                if expected:
                    if h==0:miss.append(n)
                    elif h!=j:early.append(n)
                    if e['last'][1]>0:negative.append(n)
                    if f:competing.append(n)
                if [f,h]!=[j if label=='front' else 0,expected]:role.append(n)
                if tag=='last':tails.setdefault(n,{})[t]=e
            groups[tag]=dict(n=len(selected),exact=len(selected)-len(wrong),all_roles_exact=len(selected)-len(role),
                    no_rear=len(miss),too_early=len(early),miss_on_tick=len(negative),front_on_rear=len(competing))
            failed[tag]=dict(rear_time=wrong,both_roles=role)
        risk[t]=dict(groups=groups,failures=failed,passes_rear=all(x['exact']==x['n'] for x in groups.values()),
                     passes_both=all(x['all_roles_exact']==x['n'] for x in groups.values()))
        keys=['100','200','300']+(['400'] if t=='5' else [])+['pre','end']
        motion[t]={}
        for j in keys:
            rows=[v[2][t]['nodes'][j] for v in r.values() if j in v[2][t]['nodes']]
            m=np.array(rows)
            motion[t][j]={name:errors(a) for name,a in zip(['displacement_m','yaw_rad','steer_rad','spin_rad'],
                [m[:,0],m[:,1],m[:,[2,4]].max(1),m[:,[3,5,6,7]].max(1)])}
        seq=[v[2][t]['du'] for v in r.values()]
        motion[t]['actions']=[dict(drive=errors([u[j][0] for u in seq if len(u)>j]),steer=errors([u[j][1] for u in seq if len(u)>j])) for j in range(1,max(map(len,seq)))]
    pairs=b['findings']['pairs'];assert len(pairs)==858
    ss={k:list(map(s,v[1])) for k,v in pairs.items()}
    assert all(len(z)==9 and z[0]!=0 for z in ss.values())
    def evaluate(ks,target=0,methods=(1,2,7,8)):
        result=dict(n=len(ks))
        for idx in methods:
            d=[pairs[k][1][idx]-pairs[k][1][target] for k in ks]
            result[str(idx)]=dict(**errors(d),correct=sum(ss[k][idx]==ss[k][target]!=0 for k in ks),
                         ties=sum(ss[k][idx]==0 for k in ks))
        return result
    steer=[k for k in pairs if k.endswith(('01','23'))]
    groups=dict(all=evaluate(list(pairs)),steer=evaluate(steer),drive=evaluate([k for k in pairs if k.endswith(('02','13'))]),
                diagonal=evaluate([k for k in pairs if k.endswith(('03','12'))]),progress=evaluate(steer,3,(4,5,6)))
    for z in ('V0','V1','V2'):
        groups[z]=evaluate([k for k in steer if '-'+z+':' in k])
    for same in (True,False):
        groups['same' if same else 'different']=evaluate([k for k in steer if (r[pairs[k][0][0]][0]==r[pairs[k][0][1]][0])==same])
    shifts={};gates={};rev={};timing={}
    for i in (1,2,7,8):
        def both(a,b):return ss[a][0]==ss[a][i] and ss[b][0]==ss[b][i]
        flips=[];false=[];recovered=[];lost=[];still=[];mix=[];change={};speed={}
        for k in steer:
            prior=ss[k][0]==ss[k][1];ok=ss[k][0]==ss[k][i]
            if prior and not ok:lost.append(k)
            if not prior:(recovered if ok else still).append(k)
            if not k.endswith('01'):continue
            h=k[:-2]+'23'
            interaction=[pairs[h][1][j]-pairs[k][1][j] for j in (0,i)]
            mix.append(interaction);change[k[:-3]]=interaction
            if ss[k][0]!=ss[h][0]:flips.append([k,h,both(k,h)])
            elif ss[k][i]*ss[h][i]<0:false.append(k)
        assert len(flips)==23 and len(mix)==143 and len(recovered)+len(still)==91
        rev[str(i)]=dict(both=sum(z[2] for z in flips),spurious=len(false),interaction=errors([y-x for x,y in mix]),
                 sign=sum(s(x)*s(y)>0 for x,y in mix),groups=len(mix),rows=change,flips=flips,false=false)
        for v in ('V1','V2'):
            for flip in (False,True):
                subset=[]
                for k in pairs:
                    if '-'+v+':' not in k:continue
                    h=k.replace('-'+v+':','-V0:')
                    if (ss[k][0]!=ss[h][0])==flip:subset.append(both(k,h))
                speed[v+('_reverse' if flip else '_same')]=[sum(subset),len(subset)]
        shifts[str(i)]=dict(fixed=recovered,lost=lost,still_wrong=still,speed=speed)
        if i in (7,8):
            p=groups['progress']
            gates[str(i)]=dict(steer=groups['steer'][str(i)]['correct']>=272,total=groups['all'][str(i)]['correct']>=816,
                       drive=groups['drive'][str(i)]['correct']>=284,diagonal=groups['diagonal'][str(i)]['correct']>=283,
                       progress_direction=p['6']['correct']>234,progress_err=all(p['6'][v]<p['5'][v] for v in ['mae','rmse']),
                       interactions=all(row[2] for row in flips) and not false,
                       speed=all(0<x==y for x,y in speed.values()))
    d=[plan[0]-r[n][0]+500 for n,plan in plans.items()]
    timing=dict(exact=d.count(0),**errors(d))
    assert [groups['steer'][idx]['correct'] for idx in ['1','2']]==[195,231] and groups['progress']['5']['correct']==234
    terms="progress heading_motion distance step success collision proximity smoothness near_goal_speed stalled".split()
    breakdown={}
    for key in steer:
        names,values,predicted,piece,truth=pairs[key]
        err=[x-y for x,y in zip(predicted,truth)]
        assert abs(sum(truth)-values[0])<1e-9 and abs(sum(predicted)-values[8])<1e-9
        if ss[key][8]!=ss[key][0]:
            breakdown[key]=dict(largest=terms[max(range(10),key=lambda j:abs(err[j]))],residual=err,
                actual=values[0],estimated=values[8],duration=[r[n][0]-500 for n in names],
                predicted_duration=[plans[n][0] for n in names])
    finish(out,'RESULT','TRAIN_DIAGNOSTIC_ACTOR_NO_GO',comparison=stat,methods={'1':'original','2':'transfer','7':'progress_only','8':'dense'},
           dense_errors=breakdown,risk=risk,tails=tails,motion=motion,groups=groups,interaction=rev,changes=shifts,timing=timing,gates=gates,
           physics=0,policy_queries=0,train_only=True,training_authorized=False,original_models_unchanged=True,
           direction='UNRESOLVED',development_decoded=0,gradient='NOT_TESTED',unseen_layouts='NOT_TESTED')
if __name__=='__main__':run()
