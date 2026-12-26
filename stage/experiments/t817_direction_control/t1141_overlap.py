"""T1141, GPU reductions on synchronous logged gaps. No policy or simulation."""
import gzip,json,math,fcntl,os,time,hashlib
from collections import Counter,defaultdict
import numpy as np
from t1141_io import x,R,O,H,REG,BASE,run,check
from t1093_gpu import smi,UUID

def sign(v):return int(v>1e-10)-int(v< -1e-10)
def steps(j,n):
    if j and j<=900:return j-601
    return 300 if n>=900 else None

def read(p,ref,actor):
    f=x.ROOT/p;done=x.read(f.with_name('DONE.json'));assert done['actor_sha']==actor
    with gzip.open(f,'rb') as inp:
        raw=[next(inp) for _ in range(600)]
        assert all(min(json.loads(r)['gap'])>=.05 for r in raw)
        rows=list(map(json.loads,inp))
    n=len(rows)+600;assert 700<=n==ref['steps']==done['steps']<=1800
    assert all(i==r['step'] and abs(.002*i-r['time'])<=1e-10 for i,r in enumerate(rows,601))
    assert all(not r['contact'] and r['status']=='running' for r in rows[:-1])
    assert rows[-1]['contact']==ref['contact'] and rows[-1]['status']==done['status']
    a=np.asarray([r['gap']+[r['reward'],r['terms'][6]] for r in rows],dtype=np.float64)
    assert np.isfinite(a).all() and a.shape==(n-600,4)
    return a,hashlib.sha256(b''.join(raw)).digest(),rows[0]['entered']

def envelope(a):
    g=a[:,:,:2];m=g.amax(0);v={'F':m[:,0],'R':m[:,1],'J':g.amin(2).amax(0)}
    out={'end':600+g.size(1)}
    for key,y in v.items():
        bad=y<.05;ix=int(y.argmin());mm=float(y[ix])*1000
        out[key]=dict(first=int(bad.long().argmax())+601 if bad.any() else None,n=int(bad.sum()),
            at=ix+601,min_mm=mm,need_mm=max(0.,50.-mm),gaps_mm=(g[:,ix]*1000).tolist())
    return out

def branch(a,r):
    gap=a[:,:2];n=len(a)+600
    j=[int((c<.05).long().argmax())+601 if (c<.05).any() else None for c in gap.T]
    assert j==r['first'];first=min(filter(None,j),default=None)
    full=n==1800 and not r['contact'] and r['end']=='timeout' and first is None
    assert full==r['full']
    G,P=a[:,2:].sum(0).tolist()
    assert abs(G-r['G'])<=1e-8 and abs(P-r['terms'][6])<=1e-8
    return dict(end=n,contact=bool(r['contact']),full=full,first=j,minimum=(gap.amin(0)*1000).tolist(),
        at=(gap.argmin(0)+601).tolist(),U=steps(first,n),complete=n>=900,G=G,P=P)

def zones(a):
    b=(a[:,:,:2]<.05).any(0);s=b[:,0].long()+2*b[:,1].long()
    return s+4*((s==0)&(s.cumsum(0)>0)).long()

def remainder(q,m):
    return (q[1][m:,2:].sum(0)-q[0][m:,2:].sum(0)).tolist()

def paired(q,a,b,ref):
    m=min(map(len,q));v=t.stack([r[:m] for r in q])
    ids=zones(v);diff=v[1,:,2:]-v[0,:,2:]
    bins={}
    for i,k in enumerate(['pre','front','rear','both','recovered']):
        mask=ids==i;G,P=diff[mask].sum(0).tolist();bins[k]=[int(mask.sum()),G,P]
    tail=remainder(q,m)
    full=b['full']-a['full'];clear=a['contact']-b['contact'];direction=full or clear
    assert not (full and clear)
    u=None if a['U'] is None or b['U'] is None else sign(b['U']-a['U'])
    binary=None if u is None else int(b['U']==300)-int(a['U']==300)
    if full:assert binary==u
    G,P=diff.sum(0).tolist();d=ref['delta']
    assert all(abs(l-r)<=1e-8 for l,r in [(G,d['common']),(P,d['common_terms'][6]),(tail[0],d['tail']),(tail[1],d['tail_terms'][6]),(G+tail[0],d['G'])])
    assert sum(v[0] for v in bins.values())==m
    clearP=bins['pre'][2]+bins['recovered'][2]
    votes=[sign(direction*y) for y in (G+tail[0],G,G+tail[0]-clearP)]
    return dict(full=full,clear=clear,u=u,binary=binary,bins=bins,tail=[len(q[1])-len(q[0]),*tail],G=G+tail[0],P=P+tail[1],votes=votes,common=envelope(v))

def summary(data):
    groups=defaultdict(Counter);pair=Counter()
    for name,z in data.items():
        c=z['four'];w=z['width'];r=z['N']=='rear'
        for tag in ['all',name[-1],name.split('-')[1],w,'V'+str(z['speed']),w+('_rear' if r else '_other'),w+'_'+name[-1]+('_rear' if r else '_other')]:
            u=groups[tag];u['cards']+=1
            if c['end']<1800:u['short']+=1
            if z['passes']==0:
                u['no_pass']+=1
                if c['J']['first'] is None:u['no_pass_no_J']+=1
            for k in 'FRJ':
                j=c[k]['first']
                if j:
                    u[k]+=1
                    if j<=900:u[k+'_window']+=1
                    if 700<j<800:u[k+'_feedback_short']+=1
                    if j<=700:u[k+'_pulse']+=1
            if c['J']['first'] and not (c['F']['first'] or c['R']['first']):u['split_only']+=1
        for d in 'LR':
            s=z[d];pair['pairs']+=1
            if s['u'] is None:pair['unknown']+=1
            elif s['full']:
                pair['changed']+=1
                if s['u']==s['full']:pair['U_correct']+=1
            elif s['u']:
                pair['U_false']+=1
                if not s['binary']:pair['extra_false']+=1
            if s['clear'] or s['full']:
                tag='contact' if s['clear'] else 'pass'
                for col,j in zip(['G','common','subtract'],s['votes']):pair[tag+'_'+col+'_'+str(j)]+=1
            for k in 'FRJ':
                if s['common'][k]['first']:pair['shared_'+k]+=1
        for v in z['arms'].values():
            if not v['complete']:pair['short_window']+=1
            if not v['complete'] and v['U'] is not None and v['U']<300:pair['short_positive']+=1
    p=groups['narrow_rear'];assert p['cards']==15 and groups['wide_rear']['cards']==13
    gates=dict(front=p['F']==15,front900=p['F_window']==15,U=pair['U_correct']==6 and not pair['U_false'] and not pair['unknown'],
        subtract=pair['pass_subtract_1']==6 and pair['contact_subtract_1']==9)
    return dict(cards={k:dict(v) for k,v in groups.items()},pairs=dict(pair),gates=gates)

def tests():
    a=t.tensor([[[.05,.06],[.04,.08],[.049,.05],[.05,.05]],[[.07,.08],[.05,.04],[.02,.05],[.05,.05]]],dtype=t.float64,device='cuda')
    z=envelope(a)
    assert z['J']['first']==602 and z['F']['first']==603 and z['R']['first'] is None
    assert zones(a).tolist()==[0,3,1,4]
    assert [steps(j,n) for j,n in [(900,900),(901,901),(None,899),(601,700)]]==[299,300,None,0]
    assert sign(1e-10)==sign(-1e-10)==0
    assert remainder([t.ones((3,4),device='cuda'),t.zeros((2,4),device='cuda')],2)==[-1.,-1.]
    return 10

def primary(g,stack):
    global t
    assert set(O.iterdir())=={REG}
    for path in [R.parent/'.stage_gpu.lock',R/'.stage_gpu.lock']:
        f=stack.enter_context(path.open('rb'));fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not smi('compute-apps=pid') and int(smi('gpu=temperature.gpu'))<80 and int(smi('gpu=memory.free'))>=3072
    os.environ['CUDA_VISIBLE_DEVICES']=UUID
    import torch as t
    t.set_num_threads(1);t.use_deterministic_algorithms(True);stack.enter_context(t.inference_mode())
    assert t.cuda.is_available()
    x.write(O/'START.json',dict(reg=x.sha(REG),**x.identity(),**BASE))
    nt=tests();reg=x.read(REG);refs=x.read(H/'analysis/CASES.json');data={};lines=ps=cs=checks=0
    for name in sorted({n[:-2] for n in reg['pairs']}):
        check(g);assert not set(smi('compute-apps=pid').split())-{str(os.getpid())};checks+=1
        assert int(smi('gpu=temperature.gpu'))<80
        arms={};seq=[];z={}
        for d in 'LR':
            key=name+':'+d;ref=refs[key];paths=reg['pairs'][key]
            views=[read(p,ref[label],reg['actor']) for p,label in zip(paths,['original','hold'])]
            assert views[0][1]==views[1][1] and views[0][2][1]==views[1][2][1] and views[0][2][0]<views[1][2][0]
            for tag,label,(a,_,_) in zip('BH',['original','hold'],views):
                check(g);lines+=len(a)+600
                seq.append(t.as_tensor(a,dtype=t.float64,device='cuda'));arms[d+tag]=branch(seq[-1],ref[label])
            z[d]=paired(seq[-2:],arms[d+'B'],arms[d+'H'],ref);ps+=z[d]['common']['end']-600
        m=min(map(len,seq));cs+=m
        z.update(arms=arms,four=envelope(t.stack([s[:m] for s in seq])),passes=sum(v['full'] for v in arms.values()),
            width=ref['width'],speed=ref['speed'],N=ref['natural']['end'])
        data[name]=z
    info=summary(data);assert len(data)==64 and lines==368060 and ps==103763 and cs<=76800
    dev=dict(gpu=t.cuda.get_device_name(0),peak=t.cuda.max_memory_allocated(),samples=checks)
    check(g);x.write(O/'CASES.json',data)
    x.write(O/'RESULT.json',dict(status='COMPUTED',reg=x.sha(REG),start=x.sha(O/'START.json'),cases=x.sha(O/'CASES.json'),summary=info,tests=nt,
        lines=lines,pair_steps=ps,card_steps=cs,device=dev,resources=g.stats(),**BASE,**x.identity()))
    print('computed',lines,ps,cs,dev,info['gates'])
if __name__=='__main__':run(primary)
