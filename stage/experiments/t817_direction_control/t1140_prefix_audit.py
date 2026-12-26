"""Reconstruct discrete no-breach counts from interval indicators. Independent arithmetic."""
from t1140_continue import x,O,get,retired,verify,run,BASE,check
from collections import Counter,defaultdict
def count(j,last):
    if j and j<=500:return None
    if not j and last<800:return None
    return sum(j is None or t<j for t in range(501,801))
def audit(g,stack):
    retired(get('PREFIX_START'));p=get('PREFIX_PLAN');verify(p['pins'],g)
    x.write(O/'PREFIX_AUDIT_START.json',dict(plan=x.sha(O/'PREFIX_PLAN.json'),source=x.sha(O/'PREFIX.json'),**x.identity(),**BASE))
    assert [count(k,900) for k in (500,501,800,801,None)]==[None,0,299,300,300] and count(None,799)==None
    src=get('CASES');a=src['trajectories'];z=defaultdict(Counter);out={};contacts={};lead=[]
    for root in src['action_pairs']:
        check(g);keys=[root+'-B'+str(b) for b in range(9)];v=[a[k] for k in keys]
        js=[min(filter(None,r['first'][:2]),default=None) for r in v]
        u=[count(t,r['n']) for t,r in zip(js,v)]
        assert None not in u
        for k,r,j in zip(keys,v,js):
            if r['end']=='rear':
                t=next(s for s in range(500,r['n'],100) if r['n']<=s+300)
                lead.append(j-t)
            if r['end']!='timeout' and r['n'] in [800,900]:
                contacts[k]=[r['n']//100-3,r['n']]
                assert r['warning'][3][-1]
            elif r['end']!='timeout':assert not r['warning'][3][-1]
        first=[r['marks'][0][2] for r in v];crash=[r['end']!='timeout' for r in v]
        out[root]=dict(U=u,span=max(u)-min(u),levels=list(map(lambda x:len(set(x)),[first,u,crash,[j is None for j in js]])))
        pools={'all':range(9),'wide':range(5),'local':(0,5,6,7,8)}
        if v[0]['end']=='rear':pools['base_rear']=range(9)
        pools['all_safe' if all(t==None for t in js) else 'all_breach']=range(9)
        results={}
        for key,(_,info) in src['action_pairs'][root].items():
            i,j=map(int,key);c=Counter(pairs=1)
            if u[i]!=u[j]:
                c['diff']=1
                better,worse=sorted([i,j],key=lambda b:-u[b]);delta=v[better]['G']-v[worse]['G']
                c['G0' if abs(delta)<=1e-10 else 'G1' if delta>0 else 'G-1']=1
                if not info:c['same_end_diff']=1
            if info:
                d=u[j]-u[i] if crash[i] else u[i]-u[j]
                c['U'+str((d>0)-(d<0))]=1
                c['binary_order'+str(info[2])]=1;c['J'+str(info[3])]=1
            results[(i,j)]=c
        for name,ii in pools.items():
            g0=z[name];g0['starts']+=1
            g0['changed']+=int(any(u[t]!=u[0] for t in ii));g0['binary']+=int(any(first[t]!=first[0] for t in ii))
            for (i,j),c in results.items():
                if i in ii and j in ii:g0.update(c)
    v=get('PREFIX');retired(v);gate=z['all']['U1']==get('INDEPENDENT')['actions']['all']['C900']
    assert out==v['table'] and contacts==v['contacts'] and z==v['stats'] and gate==v['gate'] and [min(lead),max(lead)]==v['lead']
    assert len(contacts)==get('INDEPENDENT')['profiles']['all']['C_seen_full'] and len(out)==72
    x.write(O/'PREFIX_INDEPENDENT.json',dict(status='PASS_DISCRETE_COUNTS',start=x.sha(O/'PREFIX_AUDIT_START.json'),stats=z,gate=gate,
        lead=[min(lead),max(lead)],contacts=contacts,starts=len(out),indicators=len(a)*300,resources=g.stats(),**x.identity(),**BASE))
    print('verified',z['all'],contacts,[min(lead),max(lead)])
if __name__=='__main__':run(audit)
