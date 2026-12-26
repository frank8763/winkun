"""Scalar recount from raw arm summaries and uncombined component forecasts."""
import math
import numpy as np
def recount(rows,pred,guard):
    def sign(x):return 1 if x>1e-9 else -1 if x< -1e-9 else 0
    def rms(xs):return math.sqrt(math.fsum(x*x for x in xs)/len(xs)) if xs else None
    arms=[{x['arm']:x for x in r['arms']} for r in rows]
    obs=[];valid=[];hist=[];safe=[];contacts=[]
    for i,x in enumerate(arms):
        u,a=x['unbraked'],x['advance']
        assert u['pre']==a['pre']
        live=bool(pred['base'][i]['late'] is not None and u['future'] and a['future'])
        valid.append(live)
        if live and all(min(a['pre'])<=v for v in a['future']+u['future']):hist.append(i)
        obs.append(min(a['gap'])-min(u['gap']))
        safe.append([r['outcome']=='arrival' and all(z>=.05 for z in r['gap']) for r in [u,a]])
        contacts.append([r['outcome']=='collision' for r in [u,a]])
    meta=dict(n=sum(valid),missing=[i for i,x in enumerate(valid) if not x],used=[i for i,x in enumerate(valid) if x and pred['used'][i]],
        history_limit=hist,true_ties=[i for i,x in enumerate(obs) if valid[i] and sign(x)==0])
    models={};err={};directions={}
    for key in ['base','update']:
        counts={k:[] for k in ['right','opposite','missed','ties','spurious']}
        decisions={k:[[],[]] for k in ['kept','unsafe','contact_release']}
        alarms=[dict(tp=[],fp=[],fn=[]) for _ in range(2)]
        signed=[];errors=[];included=[]
        for i,x in enumerate(pred[key]):
            v=x['late'];action=[]
            for j in [0,1]:
                alarm=v is not None and v['hit'][j]>=.5
                if contacts[i][j]:alarms[j]['tp' if alarm else 'fn'].append(i)
                elif alarm:alarms[j]['fp'].append(i)
                a=0.
                if v:
                    a=min(v['history']+([0.] if alarm else v['free'][j]))
                    assert abs(a-v['joint'][j])<1.e-12
                    if valid[i] and v['breach']<.5 and not alarm and a>=.05:
                        decisions['kept' if safe[i][j] else 'unsafe'][j].append(i)
                        if contacts[i][j]:decisions['contact_release'][j].append(i)
                action.append(a)
            d=action[1]-action[0];p=sign(d) if valid[i] else 0;y=sign(obs[i]);signed.append(p)
            if y:counts['right' if p==y else 'opposite' if p else 'missed'].append(i)
            elif p:counts['spurious'].append(i)
            elif valid[i]:counts['ties'].append(i)
            errors.append(1000*(d-obs[i]))
            if valid[i]:included.append(errors[-1])
        models[key]=dict(**counts,**decisions,safe=[sum(x[j] for x in safe) for j in range(2)],alarms=alarms,
            rmse=rms(included),mae=math.fsum(map(abs,included))/len(included) if included else None)
        err[key]=errors;directions[key]=signed
    pairs={};layout_errors=[]
    for axis,choices in [('rear',[(0,1),(2,3)]),('front',[(0,2),(1,3)])]:
        refs=[]
        for f in range(8):
            for a,b in choices:
                for side in [0,1]:
                    i=8*f+2*a+side;j=8*f+2*b+side
                    if valid[i] and valid[j]:refs.append((i,j))
        group=lambda i,j:sign(obs[i])*sign(obs[j])
        rec=dict(n=len(refs),reverse=sum(group(i,j)<0 for i,j in refs),same=sum(group(i,j)>0 for i,j in refs),
            informative_layouts=sorted({rows[i]['family'] for i,j in refs if abs(obs[j]-obs[i])>.001}))
        for key,p in directions.items():
            e=err[key];ok=lambda i:p[i]==sign(obs[i])
            rec[key]=dict(rmse=rms([e[j]-e[i] for i,j in refs]),
                          reverse_both=sum(ok(i) and ok(j) and group(i,j)<0 for i,j in refs),
                          same_both=sum(ok(i) and ok(j) and group(i,j)>0 for i,j in refs),
                          by_side=[rms([e[j]-e[i] for i,j in refs if rows[i]['side']==side]) for side in [1,-1]])
            if axis=='rear':layout_errors.append([[e[j]-e[i] for i,j in refs if rows[i]['family']==f] for f in range(8)])
        pairs[axis]=rec
    rng=np.random.default_rng(1048)
    ix=[rng.integers(a,b,size=(10000,b-a)).tolist() for a,b in [(0,2),(2,4),(4,8)]]
    delta=[]
    for i in range(10000):
        if i%500==0:guard()
        draw=ix[0][i]+ix[1][i]+ix[2][i]
        r=[rms([v for f in draw for v in src[f]]) for src in layout_errors]
        if None not in r:delta.append(r[0]-r[1])
    delta.sort()
    def quant(q):
        k=q*(len(delta)-1);j=int(k)
        return delta[j]+(k-j)*(delta[math.ceil(k)]-delta[j])
    boot=dict(n=10000,empty=10000-len(delta),bounds=[quant(.025),quant(.975)] if delta else None)
    vis={}
    for ix,k0 in enumerate(['front','rear']):
        for k in [4,5,6,18]:
            seq=[x for r in rows for x in r['visibility'][ix] if x['k']==k]
            vis[f'{k0}_{k}']=dict(n=len(seq),outside=sum(bool(x['outside']) for x in seq),echo=sum(bool(x['n']) for x in seq),two=sum(x['n']>1 for x in seq))
    b,u=models['base'],models['update']
    gates=dict(coverage=meta['n']>=61,speed=len(meta['used'])>=61,pairs=pairs['rear']['n']>=30,
          support=len(pairs['rear']['informative_layouts'])>=3,interval=bool(delta and quant(.025)>0),
          full=bool(meta['n'] and b['rmse']>=u['rmse']),non_ties=len(b['right'])<=len(u['right']),ties=len(b['ties'])<=len(u['ties']),
          keep=all(len(v)>=len(w) for v,w in zip(u['kept'],b['kept'])),
          no_new=not any(i not in w for v,w in zip(u['unsafe'],b['unsafe']) for i in v),no_collision=u['contact_release']==[[],[]])
    names=['center','base','advance','unbraked']
    by={}
    def good(a):return a['outcome']=='arrival' and min(a['gap'])>=.05
    for name in names:
        group=[r[name] for r in arms]
        by[name]=dict(n=len(group),front=sum(x['contact']==0 for x in group),rear=sum(x['contact']==1 for x in group),
                 clear=sum(good(x) for x in group),**{k:sum(x['outcome']==k for x in group) for k in ['arrival','collision','boundary','timeout']},
                 **{k:sum(int(x[k]) for x in group) for k in ['stopped','steps','decisions']})
    rear=[i for i,a in enumerate(arms) if a['center']['contact']==1]
    clear=[i for i,a in enumerate(arms) if good(a['center'])]
    physical=dict(by_arm=by,rear_n=len(rear),initial_safe_n=len(clear),
        rear_to_front=[[i for i in rear if arms[i][k]['contact']==0] for k in names],
        rear_to_safe=[[i for i in rear if good(arms[i][k])] for k in names],
        safe_loss=[[i for i in clear if not good(arms[i][k])] for k in names])
    return dict(physical=physical,models=models,meta=meta,pairs=pairs,bootstrap=boot,visibility=vis,gates=gates)

