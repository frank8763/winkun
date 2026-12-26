"""T1145 one-pass conversion and algebraic probes. No learner, simulation or policy."""
import json,os,fcntl,itertools,math
from collections import Counter,defaultdict
from t1145_io import x,O,M,REG,R,BASE,get,check,run
from t1145_loss import encode,project,likelihood
from t1093_gpu import UUID,smi
def synthetic():
    out={}
    for t in (1,99,100,101,199,200,201,299,300,301):
        for reason in ['front','rear','timeout','arrival','offroad','missing']:
            cause=reason if t<=300 and reason in ('front','rear') else None
            final='window_complete' if t>300 else 'collision' if cause else reason
            row=encode(min(300,t),final,cause,[False,False],[None,None])
            for j in (1,2,3):
                h=project(row,j);hit=t<=j*100 and bool(cause)
                full=t>100*j or (t==100*j and reason!='missing')
                y=1 if hit else 0 if full else None
                assert h['full']==full and h['y']==y and h['hazard']==(y if t>(j-1)*100 else None)
                assert h['cause']==(cause if hit else None)
            out[f'probe:{t}:{reason}']=row
    for bad in ('both','other'):
        try:encode(99,'collision',bad,[False,False],[None,None])
        except ValueError:continue
        raise AssertionError(bad)
    return out
def manifest():
    out={}
    with (M/'manifest.jsonl').open('rb') as f:
        for i,line in enumerate(f,1):
            if b'"split":"TRAIN"' not in line:continue
            a=json.loads(line);h=a.pop('row_hash')
            assert h==x.digest(a) and x.digest(a['label'])==a['label_hash']
            assert x.partition(a['layout_family_id'])==a['split']=='TRAIN'
            key=a['episode_id']+':'+str(a['decision_index'])
            assert key not in out;out[key]=a
    assert len(out)==2214 and i==4437
    return out
def read(reg,g):
    man=manifest();rows={};isolated=[];outcomes={};seen=set();signatures={};frames=0;clk=0.
    for key,root in sorted(reg['paths'].items()):
        check(g);p=x.ROOT/root;b=int(key[-1]);control=key.startswith('T1109')
        ds=list(map(json.loads,(p/'decisions.jsonl').read_bytes().splitlines()));frames+=len(ds)
        assert len(ds)>5
        sig=x.digest([ds[:5],ds[5]['frame'],ds[5]['query']])
        assert signatures.setdefault(key[:-3],sig)==sig
        if control and b:
            assert len(ds)>6 and ds[6]['command']['source']=='fixed'
            assert ds[5]['command']['source']=='frozen' and ds[5]['command']['a']==ds[5]['query']
            assert ds[:6]==baseline[:6] and ds[6]['frame']==baseline[6]['frame']
            isolated.append(key);continue
        if control:baseline=ds
        done=x.read(p/'DONE.json');n=done['steps']
        assert done['actor_sha']==reg['actor'] and done['name']==key[:-3] and done['b']==b and len(ds)==(n+99)//100
        for i,d in enumerate(ds):
            fr=d['frame'];a=d['command']
            assert i==d['k'] and fr['step']==i*100 and len(fr['packet'])==120
            clk=max(clk,abs(fr['time']-i*.2))
            if i==5 and b:assert a['source']==('local' if b>4 else 'wide')
            else:assert a['source']=='frozen' and a['a']==d['query']
            if i:assert fr['previous']==ds[i-1]['command']['a'] and fr['previous_count']==100
        unsafe=False;endpoint=None
        for k in ([5] if control else range(5,len(ds))):
            d=ds[k];w=done['rows'][k-(1 if control else 5)];r=w['r1'];h=w['horizons'][2];t=100*k
            assert w['step']==t and w['time']==d['frame']['time'] and w['k']==k
            hh=x.digest([v['frame']['packet'] for v in ds[k-5:k+1]]);ah=x.digest(d['command']['a'])
            assert hh==d['observation_hash'] and ah==d['action_hash'] and (hh,ah) not in seen;seen.add((hh,ah))
            row=encode(r['observed_steps'],r['terminal_status'],h['cause'],h['prior_below'],h['first_below_steps'])
            assert sum(q[0] for q in row['parts'])==min(n-t,300)
            for j,u in enumerate(w['horizons'],1):
                z=project(row,j)
                assert all(u[q]==v for q,v in z.items())
                assert u['warning']==(k==5 and z['cause']=='rear' and not any(row['prior']) and z['n']>=100)
            assert j==3 and r['eligible_regression']==r['eligible_brier']==r['window_complete']==row['brier']==z['full']
            assert z['y']==r['y_collision'] and r['censoring_reason']==(z['censored'] or 'none')
            assert r['terminal_status']==(done['status'] if n<=t+300 else 'window_complete')
            clk=max(clk,abs(r['observed_until_s']-(t+z['n'])*.002),abs(r['observed_horizon_s']-z['n']*.002))
            rid=key+':'+str(k)
            if not control:
                u=man.pop(rid);label=u['label']
                assert [u['observation_hash'],u['action_hash'],u['eligible_regression']]==[hh,ah,row['brier']]
                assert label==dict(front_mm=r['c_f_mm'],rear_mm=r['c_r_mm'],cause=z['cause'],y=z['y'],full=z['full'],
                    observed_steps=z['n'],prior_below=row['prior'],hit_step=z['hit_step'],censored=z['censored'],rtg=w['rtg'],end=done['status'],end_step=n)
            rows[rid]=dict(**row,obs=hh,action=ah,G=w['rtg'],y=z['y'],cause=z['cause'],hit=z['hit_step'])
            unsafe|=any(row['prior']) or any(row['below'])
            if z['cause']:endpoint=z['cause']
        if not control:
            assert bool(endpoint)==(done['status']=='collision')
            outcomes[key]=[endpoint or 'timeout',not unsafe and n==900 and not endpoint,n]
        else:
            role=done['rows'][-1]['horizons'][0]['cause']
            assert bool(role)==(done['status']=='collision')
            outcomes[key]=[role or 'timeout',None,n]
    assert not man and len(seen)==len(rows)==2246 and len(isolated)==128 and clk<=1e-10 and frames<=8712
    return rows,isolated,outcomes,frames,clk
def measure(rows,reg,g,stack):
    for p in [R.parent/'.stage_gpu.lock',R/'.stage_gpu.lock']:
        h=stack.enter_context(p.open('rb'));fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
    def safe():
        check(g);assert not set(smi('compute-apps=pid').split())-{str(os.getpid())}
        assert int(smi('gpu=temperature.gpu'))<80 and int(smi('gpu=memory.free'))>=3072
    safe();os.environ['CUDA_VISIBLE_DEVICES']=UUID
    import torch as t
    params=t.tensor(reg['probe'],dtype=t.float64,device='cuda').repeat(len(rows),1,1).requires_grad_(True)
    coarse,fine,cif,by_step=likelihood(params,list(rows.values()))
    assert cif.is_cuda and cif.dtype==t.float64 and t.isfinite(cif).all()
    err=max((cif.sum(-1)-1).abs().max().item(),(by_step-cif[:,:,1:]).abs().max().item())
    assert err<=1e-12 and (cif>=0).all() and (cif[:,1:,1:]>=cif[:,:-1,1:]).all()
    safe()
    for tag,loss in [('bin',coarse),('step',fine)]:
        grad=t.autograd.grad(loss.sum(),params,retain_graph=(tag=='bin'))[0]
        assert t.isfinite(loss).all() and t.isfinite(grad).all()
        for row,score,vec in zip(rows.values(),loss.detach().tolist(),grad.detach().tolist(),strict=True):
            row[tag]=[score,vec]
            assert all(v==[0.,0.] for v in vec[len(row['parts']):])
    safe();return cif[0].detach().tolist(),err,t.cuda.max_memory_allocated()
def compare(rows,outcomes):
    pairs={};profiles=defaultdict(Counter);starts=defaultdict(set)
    for name in sorted({k[:-3] for k in outcomes if k.startswith('T1097')}):
        arms=[name+'-B'+str(b) for b in range(9)]
        q=[rows[k+':5'] for k in arms]
        assert len({r['obs'] for r in q})==1 and len({r['action'] for r in q})==9 and all(r['y'] is not None for r in q)
        for i,j in itertools.combinations(range(9),2):
            a,b=q[i],q[j];l,r=outcomes[arms[i]],outcomes[arms[j]]
            whole=a['cause']!=b['cause']
            coarse=whole or len(a['parts'])!=len(b['parts'])
            fine=whole or a['hit']!=b['hit']
            contact=(l[0]=='timeout')!=(r[0]=='timeout');clear=l[1]!=r[1]
            assert (a['bin'][1]!=b['bin'][1])==coarse and (a['step'][1]!=b['step'][1])==fine
            assert not coarse or fine
            lag=abs(a['hit']-b['hit']) if not whole and fine else None
            cause=a['cause'] if not whole and fine else None
            pairs[name+':'+str(i)+str(j)]=[whole,coarse,fine,contact,clear,cause,lag]
            for group in (['all','local'] if i in (0,5,6,7,8) and j>=5 else ['all']):
                c=profiles[group];c['pairs']+=1
                for category,v in [('whole',whole),('bin',coarse),('step',fine),('contact',contact),('clear',clear)]:
                    c[category]+=int(v)
                    if v:starts[group,category].add(name)
                for a1,flag in [('contact',contact),('clear',clear)]:
                    for a2,val in [('whole',whole),('bin',coarse),('step',fine)]:c[a1+'_'+a2]+=int(flag and val)
                for a1 in ('front','rear'):
                    c[a1+'_bin']+=int(cause==a1 and coarse)
                    c[a1+'_extra']+=int(cause==a1 and not coarse)
                c['rear_B0']+=int(i==0 and l[0]=='rear');c['rescued']+=int(i==0 and l[0]=='rear' and r[1])
    for group,c in profiles.items():
        for what in ['whole','bin','step','contact','clear']:c[what+'_starts']=len(starts[group,what])
    assert len(pairs)==profiles['all']['pairs']==2592 and profiles['local']['pairs']==720 and profiles['all']['rear_B0']==200
    return pairs,{k:dict(v) for k,v in profiles.items()}
def tally(rows,outcomes,profiles):
    train={k:v for k,v in rows.items() if k.startswith('T1097')}
    controls=[v for k,v in rows.items() if k.startswith('T1109')]
    codes=Counter();phases=[Counter() for _ in range(3)];episodes=Counter()
    for key,v in train.items():
        codes['full']+=int(v['brier']);codes['censored']+=int(v['y'] is None)
        codes['segments']+=len(v['parts'])
        if v['cause']:
            codes[v['cause']]+=1;codes[v['cause']+'_full']+=int(v['brier'])
            episodes[key.rsplit(':',1)[0]]+=1
        for j,(_,c,_) in enumerate(v['parts']):phases[j][c]+=1
        if v['y'] is None:codes['observed_before_censor']+=sum(c=='S' for n,c,u in v['parts'])
    assert len(train)==2214 and len(controls)==32 and codes['full']==709 and codes['censored']==692
    fast=[];slow=[]
    for key,v in rows.items():
        if not key.startswith('T1109'):continue
        end,_,n=outcomes[key[:-2]]
        if end=='rear':
            if '-V1-' in key:
                assert [c for u,c,t in v['parts']]==['S','S','R'] and not v['brier']
                fast.append(v['parts'][-1][0])
            else:
                assert [c for u,c,t in v['parts']]==['S','S','S'] and v['brier']
                slow.append(n)
    assert len(fast)==12 and (min(fast),max(fast))==(11,92) and sorted(slow)==[894,899]
    c=profiles['all'];gates={s:bool(c[s] and c[s+'_step']==c[s]) for s in ['contact','clear']}
    gates.update(rescue=bool(c['rescued']),software=True)
    assert set(episodes)=={k for k,v in outcomes.items() if k.startswith('T1097') and v[0]!='timeout'}
    return dict(counts=dict(codes),phases=list(map(dict,phases)),contacts=len(episodes),multiplicity={str(k):v for k,v in Counter(episodes.values()).items()},
        fast=sorted(fast),slow=sorted(slow),profiles=profiles,gates=gates)
def main(g,stack):
    assert set(O.iterdir())=={REG};reg=get('REGISTRATION')
    x.write(O/'START.json',dict(reg=x.sha(REG),**x.identity(),**BASE))
    synth=synthetic();rows,isolated,outcomes,frames,clock=read(reg,g)
    assert len(synth)==60;rows.update(synth)
    mass,err,peak=measure(rows,reg,g,stack)
    pairs,profiles=compare(rows,outcomes);stats=tally(rows,outcomes,profiles);check(g)
    x.write(O/'CASES.json',dict(windows=rows,quarantined=isolated,episodes=outcomes,pairs=pairs))
    x.write(O/'RESULT.json',dict(status='COMPLETE',reg=x.sha(REG),start=x.sha(O/'START.json'),cases=x.sha(O/'CASES.json'),
        frames=frames,summary=stats,clock_error=clock,mass=mass,mass_error=err,gpu_uuid=UUID,peak_bytes=peak,
        resources=g.stats(),**BASE,**x.identity()))
    print('computed',stats['gates'],x.sha(O/'RESULT.json'))
if __name__=='__main__':run(main)
