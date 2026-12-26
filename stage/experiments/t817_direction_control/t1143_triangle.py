"""T1143. Batched double-precision return comparisons, no policy or simulator."""
from t1143_io import x,R,O,T,H,W,REG,BASE,run,check
from t1093_gpu import UUID,smi
import gzip,json,fcntl,os,math,itertools
from collections import Counter,defaultdict
import numpy as np
ARMS=['N','L','R','LH','RH']
def sign(v):return int(v>1e-10)-int(v< -1e-10)
def read(k,actor,ref,offset):
    p=x.ROOT/k;done=x.read(p.with_name('DONE.json'))
    with gzip.open(p) as h:rows=[json.loads(z) for z in h]
    m=len(rows);assert 100<m==done['steps']==ref['steps']<=1800 and done['actor_sha']==actor
    assert all(j==r['step'] and len(r['terms'])==10 for j,r in enumerate(rows,1))
    clk=max(abs(r['time']-j*.002) for j,r in enumerate(rows,1));assert clk<=1e-10
    assert all(not any(r['flags']) and not r['contact'] and r['status']=='running' for r in rows[:-1])
    assert rows[-1]['status']==done['status'] and rows[-1]['contact']==ref['contact']
    assert (done['status']=='collision')==bool(ref['contact']) and (ref['contact'] or (m==1800 and not rows[-1]['flags'][3]))
    assert all(min(v['gap'])>=.05 for v in rows[:100])
    a=t.as_tensor([r['gap']+r['terms']+[r['reward']] for r in rows],device='cuda',dtype=t.float64)
    assert a.shape==(m,13) and t.isfinite(a).all() and (a[:,2:12].sum(1)-a[:,12]).abs().max()<=1e-10
    total=a[offset:,2:].sum(0).tolist()
    assert abs(total[-1]-ref['G'])<=1e-8 and all(abs(u-v)<=1e-8 for u,v in zip(total[:-1],ref['terms'],strict=True))
    assert done['rows'][0]['k']==1 and abs(done['rows'][0]['rtg']-a[100:,12].sum().item())<=1e-8
    first=[int((z<.05).long().argmax())+1 if (z<.05).any() else None for z in a[:,:2].T]
    mm=(a[:,:2].amin(0)*1000).tolist();assert first==ref['first'] and max(abs(v-u) for v,u in zip(mm,ref['mm']))<1e-8
    full=m==1800 and not ref['contact'] and first==[None,None];assert full==ref['full']
    arm=dict(steps=m,end=ref['end'],contact=ref['contact'],mm=mm,first=first,censored=[k is None and m<1800 for k in first],full=full)
    return rows[:600],a[100:][:,[12,8,0,1]],arm,clk

def reductions(seq):
    n=len(seq);size=max(map(len,seq))
    a=t.nn.utils.rnn.pad_sequence(seq,batch_first=True)
    lengths=t.tensor(list(map(len,seq)),device='cuda')
    live=t.arange(size,device='cuda')[None,:]<lengths[:,None]
    g,p,front,rear=a.unbind(2)
    bad=live&((front<.05)|(rear<.05));seen=bad.long().cumsum(1)>0
    own=(p*(seen&~bad&live)).sum(1);G=g.sum(1);S=G-own
    i,j=t.triu_indices(n,n,1,device='cuda')
    same=live[i]&live[j]
    both=same&(~bad[i])&(~bad[j])&(seen[i]|seen[j])
    P=p[j]-p[i];dg=g[j]-g[i]
    rec=(P*both).sum(1);tail=(P*~same).sum(1)
    dG=G[j]-G[i];D=dG-tail-rec
    e=t.stack([dG,D,S[j]-S[i],tail,rec,(dg*same).sum(1),(dg*~same).sum(1)],1)
    return t.stack([G,S,own],1).tolist(),e.tolist()

def circle(a,b,c):
    v=[a,b,-c];sg=list(map(sign,v))
    return sum(v),abs(sum(sg))==3,0 in sg,min(map(abs,v))
def tests():
    a=t.tensor([[1.,-.2,.05,.05],[2.,-.3,.049,.10],[3.,-.4,.05,.09],[4.,-.5,.06,.06]],device='cuda',dtype=t.float64)
    b=t.tensor([[2.,-.3,.2,.05],[2.,-.4,.1,.06],[4.,-.6,.2,.05]],device='cuda',dtype=t.float64)
    scores,e=reductions([a,b])
    assert abs(scores[0][1]-10.9)<1e-12 and scores[1][1]==8 and abs(e[0][3]-.5)<1e-12
    assert abs(e[0][4]+.2)<1e-12 and abs(e[0][1]+2.3)<1e-12
    assert circle(1.,2.,4.)[:2]==(-1.,False) and circle(-1.,-2.,1.)[1] and circle(1e-10,2.,2.)[2]
    return 6
def edge(A,B,vals):
    z=dict(zip(['G','D','S','extra','recovered','common','tail'],vals,strict=True))
    assert abs(z['G']-z['common']-z['tail'])<=1e-8
    y=int(bool(A['contact']))-int(bool(B['contact']))
    if y:tag='contact'
    elif A['contact']:tag='both_contact'
    else:
        y=int(B['full'])-int(A['full'])
        tag='pass' if y else 'both_pass' if A['full'] else 'both_breach'
    z.update(tag=tag,direction=y,shared=min(A['steps'],B['steps'])-100,extra_steps=B['steps']-A['steps'],
             signs=[sign(z[k]) for k in 'GDS'])
    return z
def cycle(arms,edges,i,j,k):
    ab,bc,ac=[edges[a+'>'+b] for a,b in [(i,j),(j,k),(i,k)]]
    q={};flag={}
    for key in ['G','D','S','extra','recovered']:
        v,loop,tie,least=circle(ab[key],bc[key],ac[key])
        q[key]=v
        if key in 'GDS':flag[key]=[loop,tie]
        if key=='D':margin=least if loop else None
    assert max(abs(q['G']),abs(q['S']),abs(q['D']+q['extra']+q['recovered']))<1e-8
    assert not flag['G'][0] and not flag['S'][0]
    return dict(curl=q,cycle_tie=flag,equal=arms[i]['steps']==arms[j]['steps']==arms[k]['steps'],
                nonadd=abs(q['D'])>1e-8,margin=margin,error_floor=abs(q['D'])/3)
def summarize(data):
    groups=defaultdict(Counter);ed=defaultdict(Counter)
    for n,r in data.items():
        sub=r['width']+('_rear' if r['arms']['N']['end']=='rear' else '_other')
        base=['all',n[-1],n.split('-')[1],r['width'],'V'+str(r['speed']),sub]
        for scope,items in [('five',list(r['tri'].values())),('NLR',[r['tri']['N>L>R']])]:
            a=Counter(cards=1,tri=len(items))
            for z in items:
                l=z['cycle_tie']['D'][0];p=z['nonadd'];equal=z['equal']
                a['nonadd']+=p;a['loop']+=l;a['equal']+=equal;a['equal_nonadd']+=p and equal;a['equal_loop']+=l and equal
                for k in 'GDS':a[k+'_tie']+=z['cycle_tie'][k][1]
                for k in ['extra','recovered']:a[k]+=abs(z['curl'][k])>1e-8
            a['cards_nonadd']=int(a['nonadd']>0);a['cards_loop']=int(a['loop']>0)
            for group in base:groups[scope+'/'+group].update(a)
        for k,z in r['edge'].items():
            scopes=['five']
            if k in ('N>L','N>R','L>R'):scopes.append('NLR')
            if k in ('L>LH','R>RH'):scopes.append('BH')
            y=z['direction'];a=Counter(n=1,event=int(y!=0),control=int(y==0))
            for key in 'GDS':
                if y:a[key+str(sign(z[key])*y)]+=1
                if sign(z[key])!=sign(z['G']):
                    a[key+'_flip']+=1
                    if not y:a[key+'_control_flip']+=1
            a['D_S_change']=int(sign(z['D'])!=sign(z['S']))
            for scope in scopes:
                for tag in base+[z['tag']]:ed[scope+'/'+tag].update(a)
    gates={}
    for s in ['NLR','five']:
        a=groups[s+'/all'];gates[s]=dict(additive=not a['nonadd'],acyclic=not a['loop'])
    for s in ['NLR','five','BH']:
        a=ed[s+'/all'];gates[s+'_safe_and_preserved']={k:a[k+'1']==a['event'] and not a[k+'_control_flip'] for k in 'GDS'}
    return dict(tri={k:dict(+v) for k,v in groups.items()},pairs={k:dict(+v) for k,v in ed.items()},gates=gates)

def primary(g,stack):
    global t
    assert set(O.iterdir())=={REG}
    for p in [R.parent/'.stage_gpu.lock',R/'.stage_gpu.lock']:
        h=stack.enter_context(p.open('rb'));fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not smi('compute-apps=pid') and int(smi('gpu=temperature.gpu'))<80 and int(smi('gpu=memory.free'))>=3072
    os.environ['CUDA_VISIBLE_DEVICES']=UUID
    import torch as t
    t.set_num_threads(1);t.use_deterministic_algorithms(True);stack.enter_context(t.inference_mode())
    assert t.cuda.is_available()
    x.write(O/'START.json',dict(reg=x.sha(REG),gpu=UUID,**x.identity(),**BASE))
    nt=tests();reg=x.read(REG);assert reg['order']==ARMS
    cards=x.read(T/'REGISTRATION.json')['cards'];tr=x.read(T/'analysis/CASES.json');hr=x.read(H/'analysis/CASES.json')
    old=x.read(W/'COMPONENTS.json')['rows'];data={};lines=shared=nh=0;err=clk=0.
    for n,c in sorted(cards.items()):
        check(g);assert not set(smi('compute-apps=pid').split())-{str(os.getpid())} and int(smi('gpu=temperature.gpu'))<80
        arms={};prefix={};seq=[];edges={};tri={}
        for a in ARMS:
            check(g);ref=tr[n][a] if len(a)==1 else hr[n+':'+a[0]]['hold']
            pre,v,u,e=read(reg['paths'][n+':'+a],reg['actor'],ref,100 if len(a)==1 else 600)
            arms[a]=u;prefix[a]=pre;seq.append(v);lines+=u['steps'];clk=max(clk,e)
            assert prefix['N'][:100]==pre[:100]
        for a in 'LR':
            assert prefix[a]==prefix[a+'H'] and len(prefix[a])==600 and all(min(r['gap'])>=.05 for r in prefix[a])
        scores,vals=reductions(seq)
        for a,(G,S,U) in zip(ARMS,scores,strict=True):arms[a].update(G=G,S=S,own_recovered=U)
        for (i,j),values in zip(itertools.combinations(ARMS,2),vals,strict=True):
            z=edges[i+'>'+j]=edge(arms[i],arms[j],values);shared+=z['shared']
            if j==i+'H':
                v=old[n+':'+i];assert v['tag']==z['tag'] and v['direction']==z['direction']
                err=max(err,*(abs(v[key]-z[key]) for key in ('G','D','extra','recovered')));nh+=1
                assert err<=1e-8
        for i,j,k in itertools.combinations(ARMS,3):tri['>'.join([i,j,k])]=cycle(arms,edges,i,j,k)
        data[n]=dict(width=c['group'],speed=c['speed'],arms=arms,edge=edges,tri=tri)
    assert lines==449151<=576000 and len(data)==64 and nh==128 and shared<=1088000
    summary=summarize(data);check(g)
    x.write(O/'CASES.json',data);assert (O/'CASES.json').stat().st_size<6*2**20
    x.write(O/'RESULT.json',dict(status='COMPLETE',reg=x.sha(REG),cases=x.sha(O/'CASES.json'),summary=summary,
        tests=nt,lines=lines,shared=shared,old_pairs=nh,old_error=err,clock_error=clk,arms=320,edges=640,triangles=640,
        gpu_uuid=UUID,gpu_cards=64,peak_bytes=t.cuda.max_memory_allocated(),resources=g.stats(),**BASE,**x.identity()))
    print('complete',lines,shared,summary['gates'],summary['tri']['NLR/all'],summary['pairs']['BH/all'])
if __name__=='__main__':run(primary)
