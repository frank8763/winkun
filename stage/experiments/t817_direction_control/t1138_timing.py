"""T1138 paired time decomposition. CUDA float64 reductions on the common suffix only."""
import gzip,json,math,hashlib,fcntl,itertools
from collections import Counter,defaultdict
import numpy as np
from t1138_io import x,R,H,O,F,REG,BASE,run,check
def direction(v):return int(v>1e-10)-int(v< -1e-10)
def period(t):
    if t is None:return 'unseen'
    return 'pulse' if t<=700 else 'feedback' if t<=900 else 'late'
def state(first,m,end):
    if first is not None and first<=end:return 1
    return 0 if m>=end else None
def synthetic():
    assert [period(j) for j in (700,701,900,901)]==['pulse','feedback','feedback','late']
    assert state(None,850,900)==None and state(850,850,900)==1 and state(None,900,900)==0
    assert [direction(z) for z in (1.e-10,0.,-1e-10)]==[0,0,0]
    assert (np.array([.050,.049999])<.05).tolist()==[False,True]
    return 9
def load(p,m,sha):
    with gzip.open(x.ROOT/p,'rb') as f:
        h=hashlib.sha256()
        for i in range(600):h.update(next(f))
        assert h.hexdigest()==sha
        z=list(map(json.loads,itertools.islice(f,m-600)))
    assert len(z)==m-600 and all(i==v['step'] for i,v in enumerate(z,601))
    error=max(abs(v['time']-.002*v['step']) for v in z)
    assert error<=1e-10
    assert all(not v['contact'] and v['status']=='running' for v in z[:-1])
    return np.array([v['gap']+v['entered']+v['ctrl']+[v['reward'],v['terms'][6],float(bool(v['contact']))] for v in z]),error
def record(dev,paths,ref,frozen):
    b,h=ref['original'],ref['hold'];m=min(b['steps'],h['steps'])
    assert 700<=m<=1800 and ref['delta']['common_steps']==m-600
    (a,e),(z,f)=[load(p,m,frozen['prefix'][4]) for p in paths]
    assert np.isfinite(a).all() and np.isfinite(z).all()
    assert a[0,2:4].tolist()==frozen['original'] and z[0,2:4].tolist()==frozen['candidate']
    assert (z[:100,3:6]==a[:100,3:6]).all() and (z[:100,6:8]>a[:100,6:8]).all()
    v=dev.tensor(np.stack([a,z]));t=dev.t
    delta=v[1]-v[0];gap=v[:,:,:2];breach=gap<.05
    event=t.cat([breach,breach.any(2,keepdim=True),v[:,:,10:]>0],2)
    first=t.where(event.any(1),event.long().argmax(1)+601,0).tolist()
    first=[[n or None for n in row] for row in first]
    future=[]
    for i,u in enumerate([b,h]):
        assert not any(j is not None and j<=600 for j in u['first'])
        assert first[i][:2]==[j if j and j<=m else None for j in u['first']]
        assert first[i][3]==(m if u['steps']==m and u['contact'] else None)
        future.append([bool(j and j>m) for j in u['first']]+[bool(u['contact'] and u['steps']>m)])
    def span(l,r):
        if l>=r:return None
        s=delta[l:r];minima=(gap[:,l:r].amin(1)*1000).tolist()
        return dict(start=601+l,last=600+r,min_mm=minima,min_diff_mm=min(minima[1])-min(minima[0]),
            end_diff_mm=(delta[r-1,:2]*1000).tolist(),mean_action_ctrl_delta=s[:,2:8].mean(0).tolist(),
            max_abs_ctrl_delta=s[:,4:8].abs().amax(0).tolist(),G=s[:,8].sum().item(),proximity=s[:,9].sum().item())
    n=m-600
    spans=dict(pulse=span(0,100),feedback=span(100,min(300,n)),late=span(300,n),window=span(0,min(300,n)),common=span(0,n))
    for field,expected in [('G',ref['delta']['common']),('proximity',ref['delta']['common_terms'][6])]:
        total=sum(spans[k][field] for k in ['pulse','feedback','late'] if spans[k])
        assert abs(total-spans['common'][field])<=1e-8 and abs(total-expected)<=1e-8
    assert abs(spans['common']['G']+ref['delta']['tail']-ref['delta']['G'])<=1e-8
    windows={}
    for tag,end in [('pulse',700),('window',900),('common',1800)]:
        flags=[[state(j,m,end) for j in row] for row in first]
        diff=[None if None in (u,w) else u-w for u,w in zip(*flags)]
        windows[tag]=dict(event=flags,safe_change=diff[2],contact_avoided=diff[3],margin_sign=direction(spans[tag]['min_diff_mm']))
    at={str(j):(delta[j-601,:2]*1000).tolist() for j in sorted({j for row in first for j in row if j})}
    lead=[[2*(j-700) if j else None for j in row] for row in first]
    return dict(m=m,first=first,after_common=future,lead_ms=lead,at_event_diff_mm=at,spans=spans,windows=windows,
       side=ref['side'],arm=ref['arm'],width=ref['width'],speed=ref['speed'],natural_rear=ref['natural']['end']=='rear',
       full_change=int(h['full'])-int(b['full']),contact_avoided=int(bool(b['contact']))-int(bool(h['contact'])),
       tail=ref['delta']['tail'],G=ref['delta']['G']),max(e,f)
def counts(rows):
    c=Counter()
    for r in rows:
        y=r['full_change'];a=r['contact_avoided'];c['n']+=1
        if y:c['gain' if y>0 else 'loss']+=1
        if a:c['additional' if a<0 else 'removed']+=1
        for j,role in enumerate(['front','rear','joint','contact']):
            for i,k in enumerate(['old','hold']):
                hit=r['first'][i][j]
                c[k+'_'+role+'_'+period(hit)]+=1
                if hit and hit>=800:c[k+'_'+role+'_at_least_200ms']+=1
        for w in ('pulse','window'):
            for e,d in [('safe_change',y),('contact_avoided',a)]:
                s=r['windows'][w][e]
                tag='unknown' if s is None else ('correct' if d else 'stable') if d==s else 'false' if not d else 'missed' if not s else 'reverse'
                c[w+'_'+e+'_'+tag]+=1
            if y:
                for k,val in [('margin',r['spans'][w]['min_diff_mm']),('G',r['spans'][w]['G']),('prox',r['spans'][w]['proximity'])]:
                    c[w+'_'+k+'_'+str(direction(val)*y)]+=1
        if y:c['total_G_'+str(direction(r['G'])*y)]+=1
        if a:
            c['total_G_contact_'+str(direction(r['G'])*a)]+=1
            c['common_G_contact_'+str(direction(r['spans']['common']['G'])*a)]+=1
    return dict(c)
def groups(data):
    ans=defaultdict(list)
    for key,r in data.items():
        levels=['all',r['arm'],r['side'],r['side']+r['arm'],r['width'],'V'+str(r['speed']),key.split('-')[1]]
        if r['width']=='narrow' and r['natural_rear']:levels+=['narrow_rear','narrow_rear_'+r['arm']]
        if r['full_change']:levels+=['gains' if r['full_change']>0 else 'losses']
        if r['contact_avoided']==-1:levels+=['added']
        for l in levels:ans[l].append(r)
    return {k:counts(v) for k,v in ans.items()}
def primary(g,stack):
    assert set(O.iterdir())=={REG};reg=x.read(REG)
    from t1098_fit import Device
    from t1093_gpu import smi
    for p in (R.parent/'.stage_gpu.lock',R/'.stage_gpu.lock'):
        file=stack.enter_context(p.open('rb'));fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not smi('compute-apps=pid') and int(smi('gpu=temperature.gpu'))<80 and int(smi('gpu=memory.free'))>=3072
    x.write(O/'START.json',dict(reg=x.sha(REG),**x.identity(),**BASE))
    tests=synthetic();dev=Device(g);assert dev.gpu;stack.enter_context(dev.t.inference_mode())
    data={};time_error=0.;refs=x.read(H/'analysis/CASES.json');frozen=x.read(F/'FROZEN.json')['rows']
    for key,paths in reg['pairs'].items():
        check(g);dev.check()
        data[key],err=record(dev,paths,refs[key],frozen[key]);time_error=max(time_error,err)
    profiles=groups(data);c=profiles['all']
    assert c['n']==128 and c['gain']==4 and c['loss']==2 and c['additional']==9 and profiles['narrow_rear']['n']==30
    gates={w:(c.get(w+'_safe_change_correct',0)==6 and c.get(w+'_safe_change_stable',0)==122) for w in ['pulse','window']}
    gates['four_lower_in_pulse']=profiles['gains'].get('pulse_G_-1',0)==4
    gates['all_added_front_in_pulse']=profiles['added'].get('hold_front_pulse',0)==9
    gates['all_added_front_one_packet']=profiles['added'].get('hold_front_at_least_200ms',0)==9
    lines=2*sum(v['m'] for v in data.values());common=lines//2-600*128
    assert lines<=460800 and common<=153600
    x.write(O/'CASES.json',data)
    x.write(O/'RESULT.json',dict(status='COMPUTED',reg=x.sha(REG),start=x.sha(O/'START.json'),cases=x.sha(O/'CASES.json'),
        tests=tests,clock_error=time_error,lines=lines,common=common,profiles=profiles,gates=gates,device=dev.summary(),**x.identity(),**BASE))
    print('primary',gates,lines,common,dev.dev)
if __name__=='__main__':run(primary)
