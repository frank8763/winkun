"""Post-score time-window accounting; no simulator or fitting."""
from t1178_control import *
import gzip,math
from t1202_control import same
B=R/'t1233_visible_boundary'
T=B/'CONTINUE'
D0=T/'DEV'
A=B/'WINDOW_AUDIT'
def cold(q):
    rows={}
    for k,(pr,*_) in load(D0/'COLD.json').items():
        f,=D0.glob('COLLECT_*/'+k+'/ticks.jsonl.gz')
        with gzip.open(f,'rt') as h:seq=[json.loads(s) for s in h]
        n=len(seq);end=seq[-1];full=n>=800
        hit=end['flags'][0]
        rear=hit and 'real_circle_obs_1' in end['contact']
        cause=('rear' if rear else 'front' if 'real_circle_obs_0' in end['contact'] else 'other') if hit else 'none'
        window=min(1000*min(s['gap']) for s in seq[500:800])
        total=min(1000*min(s['gap']) for s in seq)
        allow=full and all(m-q*sd>=50 for m,sd in zip(pr[2],pr[3]))
        later=allow and hit and n>800
        low=allow and not hit and total<50
        missed=full and rear and n==800 and pr[5]!=2
        fp=full and (n>800 or not hit) and pr[5]!=0
        rows[k]=[full,allow,later,low,missed,fp,window,total,n,pr[2][1],pr[4],cause]
    return rows
def main(q):
    import torch as t
    t.set_num_threads(1)
    from t1202_gpu import gpu
    z=load(D0/'MAIN.json')['truth'];out=load(D0/'GPU.json')
    ks=sorted(z);ps=[out[k][0] for k in ks]
    c=gpu([r[5] for r in ps]);n=gpu([z[k][4] for k in ks])
    mu=gpu([r[2] for r in ps]);sd=gpu([r[3] for r in ps])
    full=gpu([z[k][0] for k in ks])==300
    lo=gpu([z[k][6] for k in ks]).amin(1);g=gpu([z[k][2] for k in ks]).amin(1)
    allow=full&((mu-q*sd).amin(1)>=50)
    hit=gpu([z[k][5]=='collision' for k in ks]).bool()
    late=allow&hit&(n>800);below=allow&(~hit)&(lo<50)
    misses=full&gpu([z[k][1]=='rear' for k in ks]).bool()&(c!=2)
    fp=full&gpu([z[k][1]=='none' for k in ks]).bool()&(c>0)
    flags=t.stack([full,allow,late,below,misses,fp],1).tolist()
    rows={}
    for i,k in enumerate(ks):
        # The original main score only records the window role, so consult the final contact for the later role.
        role='none'
        if z[k][5]=='collision':
            if z[k][4]<=800:role=z[k][1]
            else:
                f,=D0.glob('COLLECT_*/'+k+'/ticks.jsonl.gz')
                with gzip.open(f,'rb') as stream:last=json.loads(stream.readlines()[-1])
                assert last['step']==z[k][4]
                roles=set(last['contact'])&{'real_circle_obs_0','real_circle_obs_1'}
                assert len(roles)==1
                role={'real_circle_obs_0':'front','real_circle_obs_1':'rear'}[roles.pop()]
        rows[k]=flags[i]+[float(g[i]),float(lo[i]),int(n[i]),float(mu[i,1]),ps[i][4],role]
    return rows
def limit(*args):raise TimeoutError()
if __name__=='__main__':
    with locked():
        signal.signal(signal.SIGALRM,limit)
        adm=health()
        assert not A.exists() and not (B/'STOP').exists() and not (T/'STOP').exists()
        assert sha(T/'RESULT.json')=='45de732e78b6e16d1b2a251a4a7558628b5a4ce8ecf90624f342da46b1d9ad19'
        assert sha(T/'Q95.json')=='d6718048255bfc7a3e5b492da075a30791c12b74c3a5ffcf22e18044e67c8f74'
        assert sha(D0/'COMPARE.json')=='7c4347a3c699a48129b6817b5e7e96c6b69716c0a529a584c14a49a3604fc652'
        chk=load(D0/'COMPARE.json')
        assert chk['seal']==sha(D0/'PREDICTION_SEAL.json') and chk['main']==sha(D0/'MAIN.json')
        verify(load(D0/'PREDICTION_SEAL.json')['pins'])
        retire([(z['pid'],z['ticks']) for z in map(load,T.glob('*OWNER.json'))])
        assert time.monotonic()+180<load(T/'OWNER.json')['until']
        A.mkdir()
        inputs={rel(f):sha(f) for f in [Path(__file__).resolve(),D/'T1233_WINDOW_AUDIT.md',T/'RESULT.json',T/'Q95.json',D0/'COMPARE.json',D0/'PREDICTION_SEAL.json']}
        put(A/'REGISTRATION.json',dict(inputs=inputs,resource=adm,rows=192,prior_results_known=True,physics=0,updates=0))
        try:
            q=load(T/'Q95.json')['q']
            for route,fn in [('INDEPENDENT',cold),('MAIN',main)]:
                health();signal.alarm(90)
                rows=fn(q);assert len(rows)==192
                put(A/(route+'.json'),rows);signal.alarm(0)
            rows=load(A/'INDEPENDENT.json')
            stats=same(rows,load(A/'MAIN.json'))
            out={}
            for i in range(3):
                d={k:v for k,v in rows.items() if k.endswith('V'+str(i))}
                out[str(i)]={m:sum(v[j] for v in d.values()) for j,m in enumerate(['full','permit','late_collision','no_collision_below50','miss','false'])}
                out[str(i)]['late_rear']=sum(v[2] and v[11]=='rear' for v in d.values())
            s=load(T/'RESULT.json');r=load(D0/'AUDIT.json')['risk']
            assert sum(z['permit'] for z in out.values())==r['permit']
            assert sum(z['full'] for z in out.values())==s['full']
            assert sum(z['miss'] for z in out.values())==sum(s['complete_cm'][2][:2])
            verify(inputs)
            put(A/'RESULT.json',dict(agreement=stats,by_arm=out,misses={k:v for k,v in rows.items() if v[4]},false_alarms={k:v for k,v in rows.items() if v[5]},end=health(),schema='full permit late_collision no_collision_below50 missed_rear false_alarm window_min_mm total_min_mm end_step rear_mu_mm p terminal_contact'))
        except BaseException:
            signal.alarm(0);put(A/'FAILED.json',dict(error=traceback.format_exc()));raise
