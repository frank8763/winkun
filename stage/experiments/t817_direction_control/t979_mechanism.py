"""Read-only decomposition of the first update and paired training coverage."""
import math
import numpy as np
import t979_sampling as plan
import t978_policy as net

def split_gradient(rows,rm,sm):
    # First epoch is on-policy. d log p / d b_j for a constant shift of mean j
    # is epsilon_j / sigma_j at t=0, and sqrt((1-rho)/(1+rho)) times that later.
    a,b=map(lambda m:np.array(m['advantages']),(rm,sm))
    assert len(a)==len(b)==sum(r['decisions'] for r in rows)
    noise=[np.random.default_rng(979000+i).normal(size=(r['decisions'],2)) for i,r in enumerate(rows)]
    root=np.zeros((16,3,2))
    nz=np.zeros(2,dtype='i8');mass=np.zeros(2);after=np.zeros(2,dtype='i8')
    flips=0;ch=0;j=0
    def cost(k,t):
        v=rows[k]
        if t>=v['decisions']:return np.zeros(2)
        return np.array(v['costs'])-v['prefix'][t]
    for t in range(max(r['decisions'] for r in rows)):
        for i,r in enumerate(rows):
            if t>=r['decisions']:continue
            other=rows[i^16];task=r['reward']-other['reward']
            coef=.5+.5*(np.array(rows[i^32]['costs'])+rows[i^48]['costs'])
            adjustment=-coef*(cost(i,t)-cost(i^16,t))
            assert abs(a[j]-task)<1.e-11 and abs(b[j]-task-sum(adjustment))<1.e-11
            nz+=abs(adjustment)>1.e-10;mass+=abs(adjustment)
            if t>=other['decisions']:after+=abs(adjustment)>1.e-10
            flips+=int(a[j]*b[j]<0);ch+=int(abs(a[j]-b[j])>1e-10)
            score=noise[i][t]/net.SIGMA
            if t:score*=math.sqrt((1-net.RHO)/(1+net.RHO))
            root[i%16]-=np.outer([task,*adjustment],score)/(64*84)
            j+=1
    assert j==len(a)
    g=root.sum(0)
    np.testing.assert_allclose(g[0],rm['first_gradient'][-2:],rtol=0,atol=1.e-11)
    np.testing.assert_allclose(g.sum(0),sm['first_gradient'][-2:],rtol=0,atol=1.e-11)
    return dict(valid=j,nonzero=nz.tolist(),after_partner=after.tolist(),l1=mass.tolist(),changed=ch,sign_flips=flips,
                bias_grad_task_front_rear=g.tolist(),bias_grad_total=g.sum(0).tolist(),root_gradients=root.tolist())

def diagnose(fit,training):
    models=fit['models']
    out={};vis={}
    for group in plan.SETS:
        ix=plan.subrows(group)
        rows=[fit['labels'][i] for i in ix];data=[training[i] for i in ix]
        for i,r in enumerate(rows):
            assert r['key']==data[i]['key'] and r['arm']==data[i]['arm']
            assert data[i]['seed']==979000+i
        low=lambda r:r['gap'][1]<.05
        entries={}
        for i in range(16):
            block=rows[i::16];u=data[i::16]
            assert len(set(t['packet'] for t in u))==1 and len(block)==4
            pairs=[(block[k],block[k+1]) for k in (0,2)]
            entries[block[0]['key']]=dict(
                low=sum(map(low,block)),clear=sum(t['clear'] for t in block),
                paired_mixed=sum(low(v)!=low(w) for v,w in pairs),
                paired_solved=sum((low(v) and w['clear']) or (low(w) and v['clear']) for v,w in pairs),
                reward_diff=sum(v['reward']!=w['reward'] for v,w in pairs),
                front_hit=sum(t['contact']==0 for t in block),rear_hit=sum(t['contact']==1 for t in block),
                rear_min_cm=[100*t['gap'][1] for t in block],
                rear_seen=[t['rear_count'] for t in u],initial_rays=u[0]['first_rays'],
                direct_cost_contrast=sum(abs(v['costs'][1]-w['costs'][1])>1e-10 for v,w in pairs))
        agg={k:sum(item[k] for item in entries.values()) for k in ['low','clear','paired_mixed','paired_solved','front_hit','rear_hit','direct_cost_contrast']}
        sup=fit['support'][group]
        assert agg['low']==sup['rear']['unsafe']
        assert {k for k,v in entries.items() if v['low']}==set(sup['rear']['roots'])
        assert {k for k,v in entries.items() if 0<v['low']<4}==set(sup['rear']['mixed'])
        assert {k for k,v in entries.items() if v['low'] and v['clear']}==set(sup['rear']['with_clear'])
        assert agg['front_hit']==sup['front']['contacts'] and agg['rear_hit']==sup['rear']['contacts']
        agg['rear_low_with_prior_echo']=sum(low(r) and x['seen_before_low'] for r,x in zip(rows,data))
        agg['rear_low_without_prior_echo']=agg['low']-agg['rear_low_with_prior_echo']
        agg['rear_low_after_04s_echo']=sum(low(r) and x['lead_frames']>=200 for r,x in zip(rows,data))
        agg['rear_low_active_roots']=sum(v['paired_solved']>0 for v in entries.values())
        agg['prefix']=split_gradient(rows,models[group+'_reward'],models[group+'_remaining'])
        out[group]=dict(roots=entries,totals=agg)
    changes=[]
    for a,b in zip(*[plan.subrows(g) for g in plan.SETS]):
        if a==b:continue
        x,y=[training[i] for i in (a,b)]
        assert x['seed']==y['seed'] and x['key'][1:]==y['key'][1:]
        n=min(len(x['input']),len(y['input']))
        first=next((j for j in range(n) if not np.array_equal(x['input'][j],y['input'][j])),None)
        assert np.array_equal(x['actions'][:n if first is None else first],y['actions'][:n if first is None else first])
        changes.append(dict(key=y['key'],arm=y['arm'],first_input_difference=first,
                            common=n,initial_rays=[x['first_rays'],y['first_rays']],
                            first_action_delta=(y['actions'][0]-x['actions'][0]).tolist(),
                            rear_low=[low(fit['labels'][i]) for i in (a,b)],first_echo=[x['first_echo'],y['first_echo']]))
    assert len(changes)==32
    vis=dict(same_initial=sum(c['first_input_difference']!=0 for c in changes),
             same_all_common=sum(c['first_input_difference'] is None for c in changes),
             same_all_risk_changed=sum(c['first_input_difference'] is None and c['rear_low'][0]!=c['rear_low'][1] for c in changes),
             changes=changes)
    return dict(training=out,paired_observation=vis)

def initial_sensitivity(fit,training,traces):
    """Post-hoc descriptive readout on saved first packets. Zero hidden state, no fitting."""
    def features(x):
        return np.r_[1.-x[:48].astype('f8'),x[48:57],x[117:119]]
    def evaluate(params,x):
        # Explicit reset/update/new GRU gate equations with the initial memory zero.
        a={k:np.asarray(v) for k,v in params.items()}
        y=np.tanh(a['encoder.0.weight']@x+a['encoder.0.bias'])
        gates=a['memory.weight_ih']@y+a['memory.bias_ih']
        r,z,b=np.split(gates,3);hr,hz,hb=np.split(a['memory.bias_hh'],3)
        sig=lambda u:1/(1+np.exp(-u))
        h=(1.-sig(z+hz))*np.tanh(b+sig(r+hr)*hb)
        return np.tanh(a['head.weight']@h+a['head.bias'])
    out={}
    for name,m in fit['models'].items():
        for v in traces.values():
            first=evaluate(m['state'],features(v['obs']))
            np.testing.assert_allclose(first,v[name][0],atol=5.e-8,rtol=0)
        pairs=[]
        for i in plan.REAR:
            a,b=[training[plan.subrows(g)[i]]['input'][0] for g in plan.SETS]
            assert np.array_equal(a[48:],b[48:])
            x,y=[evaluate(m['state'],v) for v in (a,b)]
            pairs.append(dict(id=i,changed_beams=int((a!=b).sum()),max_range_diff_m=float(abs(a-b).max()*6.),
                              base=x.tolist(),shift=y.tolist(),change=(y-x).tolist()))
        changes=np.array([r['change'] for r in pairs])
        out[name]=dict(roots=pairs,median_abs=np.median(abs(changes),0).tolist(),
                       drive_up=int((changes[:,0]>0).sum()),max_abs=abs(changes).max(0).tolist())
    return out
