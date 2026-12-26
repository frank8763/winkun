"""T1149: rigid-motion compensation in six visible packets. No learner or simulator."""
import os,math,fcntl,json,gzip
from collections import Counter
import numpy as np
from t1149_io import x,O,R,H,S,REG,get,run,check,BASE
from t1093_gpu import UUID,smi
THETA=np.linspace(-.75*np.pi,.75*np.pi,48,dtype='f4').astype(float)
UNIT=np.stack([np.cos(THETA),np.sin(THETA)],axis=1)
def rotation(a):
    c,s=math.cos(a),math.sin(a)
    return np.array([[c,-s],[s,c]])
def track(p):
    assert p.shape==(6,51) and np.isfinite(p).all()
    v=p[:,48:50];w=2*p[:,50]
    az=np.zeros(6);shift=np.zeros((6,2))
    for i in reversed(range(5)):
        az[i]=az[i+1]-.1*(w[i]+w[i+1])
        shift[i]=shift[i+1]-.1*(rotation(az[i])@v[i]+rotation(az[i+1])@v[i+1])
    points=[];sides=set()
    for j,r in enumerate(p):
        d=r[:48]*6
        for side in (-1,1):
            ids=np.flatnonzero((side*THETA>0)&(d>0)&(d<1.5))
            if len(ids)<2:continue
            a,b=d[ids[0]]*UNIT[ids[0]],d[ids[-1]]*UNIT[ids[-1]]
            u=b-a;length=np.linalg.norm(u)
            if not 1e-6<length<=.44001:continue
            mid=(a+b)*.5;normal=np.array([-u[1],u[0]])/length
            z=mid+np.sign(mid@normal)*math.sqrt(max(0.,.22**2-.25*length**2))*normal+[.48,0.]
            if z[0]>=.15:continue
            sides.add(side);points.append((j,z,rotation(az[j])@z+shift[j]))
    frames=sorted(set(z[0] for z in points))
    fit=None
    if len(frames)==len(points) and len(frames)>=2 and len(sides)==1:
        t=(np.array(frames)-5)*.2;dt=t-t.mean()
        coords=np.array([np.r_[a,b] for _,a,b in points])
        slope=dt@coords/(dt@dt);at=coords.mean(0)-t.mean()*slope
        fit=np.r_[at[:2],slope[:2],at[2:],slope[2:]].tolist()
    return dict(count=len(frames),lag=5-frames[-1] if frames else None,fit=fit,ego=[*v[-1].tolist(),float(w[-1])])

def freeze(g,reg):
    rows={};nf=0;clk=0.
    for key,path in sorted(reg['paths'].items()):
        check(g);pack=[]
        with (x.ROOT/path/'decisions.jsonl').open() as f:
            for k,line in enumerate(f):
                d=json.loads(line);fr=d['frame'];u=d['command'];nf+=1
                assert d['k']==k and fr['step']==100*k and len(fr['packet'])==120
                clk=max(clk,abs(fr['time']-k*.2))
                pack.append(fr['packet'])
                if k<5:continue
                hist=pack[-6:];oh=x.digest(hist);ah=x.digest(u['a'])
                assert (oh,ah)==(d['observation_hash'],d['action_hash'])
                if k==5 and key[-1]!='0':assert u['source']==('wide' if int(key[-1])<=4 else 'local')
                else:assert u['source']=='frozen' and u['a']==d['query']
                rows[key+':'+str(k)]=dict(obs=oh,action=ah,**track(np.array([p[:48]+p[53:56] for p in hist])))
    assert len(rows)==2214 and nf==5454 and clk<=1e-10
    x.write(O/'VISIBLE.json',rows)
    return rows,nf,clk

def angle(q):
    a,b,c,d=q[3:7]
    return math.atan2(2*(b*c+a*d),1-2*(c*c+d*d))
def labels(g,reg,signals):
    truth=x.read(H/'CASES.json')
    fam=set(x.read(S/'split_manifest.json')['TRAIN'])
    cards={k:v for k,v in x.read(S/'REGISTRATION.json')['cards'].items() if v['split']=='TRAIN'}
    assert len(cards)==72 and {v['layout'] for v in cards.values()}==fam
    rows={};inputs=[];steps=0;clk=0.
    for key,path in sorted(reg['paths'].items()):
        check(g);c=cards[key[:-3]];assert c['radius'][1]==.22 and c['layout']==key.split('-V')[0]
        q=[];gaps=[];end=None
        with gzip.open(x.ROOT/path/'ticks.jsonl.gz','rb') as f:
            for j,ln in enumerate(f,1):
                z=json.loads(ln);assert j==z['step'] and not end
                clk=max(clk,abs(z['time']-j*.002))
                q.append(z['qpos'][:2]+[angle(z['qpos'])]);gaps.append(z['gap'])
                assert bool(z['contact'])==(z['status']=='collision')
                if z['status']!='running':
                    end={('real_circle_obs_0',):'front',('real_circle_obs_1',):'rear',():'timeout'}[tuple(z['contact'])]
                    assert z['status']==('timeout' if end=='timeout' else 'collision')
        n=len(q);steps+=n
        assert end and 500<n<=900 and (end!='timeout' or n==900)
        gap=np.array(gaps);poses=np.array(q)
        first=[int(h[0])+1 if len(h) else None for h in (np.flatnonzero(gap[:,j]<.05) for j in range(2))]
        safe=end=='timeout' and not any(first)
        assert truth['episodes'][key]==[end,safe,n]
        for t in range(500,n,100):
            rid=key+':'+str(t//100);v=signals[rid];old=truth['windows'][rid]
            a=min(n-t,300)
            typ=end if n<=t+300 and end!='timeout' else ('full' if a==300 else 'censored')
            seen=[-1 if j and j<=t else j-t if j and j<=t+a else 0 if a==300 else -2 for j in first]
            hit=typ in ('front','rear')
            assert [old['first'],old['hit'],old['cause'],old['brier'],old['obs'],old['action']]==[
                seen,a if hit else None,typ if hit else None,a==300,v['obs'],v['action']]
            rows[rid]=dict(n=a,label=typ,first=seen,pass50=safe)
            z=poses[t-1:t+a];theta=z[0,2];rot=rotation(-theta)
            vehicle=np.zeros((301,3));vehicle[:a+1,:2]=(z[:,:2]-z[0,:2])@rot.T
            vehicle[:a+1,2]=z[:,2]-theta
            vel=np.array(c['velocity'][1]);pos=np.array(c['origin'][1])+.002*t*vel
            inputs.append((rid,a,np.r_[rot@(pos-z[0,:2]),rot@vel],vehicle))
    assert steps==530869 and clk<=1e-10 and rows.keys()==signals.keys()
    return rows,inputs,steps,clk

def geometry(t,src):
    x0,y0=src.unbind(-1);a=x0.abs();b=y0.abs()
    body=t.hypot((a-.43).clamp_min(0),(b-.27).clamp_min(0))
    tire=t.hypot(((a-.30).abs()-.12).clamp_min(0),(b-.305).clamp_min(0))
    return t.minimum(body,tire)-.22
def motion(t,z,a):
    u,v=z.unbind(-1);c=a.cos();s=a.sin()
    return t.stack([c*u-s*v,s*u+c*v],dim=-1)
def project(g,stack,rows,data,sig):
    for p in [R.parent/'.stage_gpu.lock',R/'.stage_gpu.lock']:
        f=stack.enter_context(p.open('rb'));fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    def safe():
        g.check(True);check(g)
        assert not set(smi('compute-apps=pid').split())-{str(os.getpid())}
        assert int(smi('gpu=temperature.gpu'))<80 and int(smi('gpu=memory.free'))>=3072
    safe();os.environ['CUDA_VISIBLE_DEVICES']=UUID
    import torch as t
    def vec(z):return t.as_tensor(np.array(z),dtype=t.float64,device='cuda')
    j=t.arange(1,301,dtype=t.float64,device='cuda')[None,:];T=.002*j
    def earliest(mask):
        return t.where(mask,j,301).amin(1).to(t.int64).masked_fill(~mask.any(1),0)
    ex=geometry(t,vec([[-.3,.525],[.3,-.575],[0.,.49],[1.,0.]]))
    assert (ex-vec([0.,.05,0.,.35])).abs().max().item()<1e-12
    assert earliest(j==300).item()==300 and earliest(j==299).item()==299 and earliest(j>300).item()==0
    assert abs(motion(t,vec([[1.,0.]]),vec([math.pi/2]))[0,1].item()-1)<1e-12
    for start in range(0,len(data),192):
        check(g)
        chunk=data[start:start+192];keys=[z[0] for z in chunk]
        n=vec([z[1] for z in chunk])[:,None];truth=vec([z[2] for z in chunk]);car=vec([z[3] for z in chunk])
        pars=vec([sig[k]['fit'] or [0.]*8 for k in keys]);speed=vec([sig[k]['ego'] for k in keys])
        u=speed[:,None,:2];w=speed[:,2:3]
        def line(p):return p[:,None,:2]+T[:,:,None]*p[:,None,2:]
        rel=line(pars[:,:4]);est=line(pars[:,4:]);real=line(truth)
        for k in keys:rows[k]['pred']={}
        outputs=[]
        for before in [True,False]:
            s=T-.002*int(before)
            offset=u*s[:,:,None]
            pos=car[:,:-1] if before else car[:,1:]
            z=(motion(t,rel,.002*w)+motion(t,u*.002,-w*s)) if before else rel
            values=[z,motion(t,est-offset,-w*s),motion(t,real-offset,-w*s),
                    motion(t,est-pos[:,:,:2],-pos[:,:,2]),motion(t,real-pos[:,:,:2],-pos[:,:,2])]
            outputs.append([geometry(t,f) for f in values])
        for col,tag in enumerate('ABPVJ'):
            pre=outputs[0][col];post=outputs[1][col]
            assert pre.is_cuda and pre.dtype==t.float64 and t.isfinite(pre).all() and t.isfinite(post).all()
            valid=(j<=n) if tag in 'VJ' else (j<=300)
            hit=earliest((pre<=0)&valid).tolist()
            breach=earliest((post<.05)&valid).tolist()
            mm=(1000*pre.gather(1,n.long()-1)).flatten().tolist()
            for k,a,b,h in zip(keys,hit,breach,mm,strict=True):
                rows[k]['pred'][tag]=None if tag in 'ABV' and sig[k]['fit'] is None else [a,b,h]
        if start%768==0:safe()
    safe();return t.cuda.max_memory_allocated()

def report(rows,sig):
    tail={k for k,z in rows.items() if z['label']=='rear' and z['n']>=299}
    names={k.split('-B')[0] for k in tail}
    result=dict(labels=dict(Counter(z['label'] for z in rows.values())),tail=sorted(tail),groups={},first={},breach={},
        visible=dict(Counter(str(v['count']) for v in sig.values())),unavailable=sum(v['fit'] is None for v in sig.values()),
        pass50=sum(v['pass50'] and k.endswith(':5') for k,v in rows.items()))
    assert result['labels']==dict(rear=600,front=216,full=706,censored=692)
    assert sum(z['n']==300 for z in rows.values())==709
    ids={'rear':[k for k,z in rows.items() if z['label']=='rear'],'tail':sorted(tail),
         'late299':[k for k in tail if rows[k]['n']==299],'late300':[k for k in tail if rows[k]['n']==300],
         'full':[k for k,z in rows.items() if z['label']=='full'],
         'sibling_full':[k for k,z in rows.items() if k.endswith(':6') and k.split('-B')[0] in names and z['label']=='full']}
    for group,keys in ids.items():
        result['groups'][group]={}
        for tag in 'ABPVJ':
            pred=[(rows[k]['n'],rows[k]['pred'][tag][0]) for k in keys if rows[k]['pred'][tag] is not None]
            cell=dict(n=len(keys),missing=len(keys)-len(pred),alarm=sum(p>0 for n,p in pred))
            if group not in ('full','sibling_full'):
                cell.update(timely=sum(0<p<=n for n,p in pred),within1=sum(p>0 and abs(p-n)<=1 for n,p in pred),
                    timely1=sum(p>0 and 0<=n-p<=1 for n,p in pred),late=sum(p>n for n,p in pred))
            result['groups'][group][tag]=cell
    for side,i in [('front',0),('rear',1)]:
        result['first'][side]=dict(Counter('prior' if z['first'][i]==-1 else 'hit' if z['first'][i]>0 else 'clear'
            if z['first'][i]==0 else 'competing' if z['label'] in ('rear','front') else 'unknown' for z in rows.values()))
    for tag in 'AB':
        for group in ('hit','clear'):
            seq=[z for z in rows.values() if (z['first'][1]>0 if group=='hit' else z['first'][1]==0)]
            valid=[(z['first'][1],z['pred'][tag][1]) for z in seq if z['pred'][tag] is not None]
            result['breach'][tag+group]=[len(seq),len(seq)-len(valid),sum(0<p<=(h or 300) for h,p in valid)]
    for k,z in rows.items():
        if z['label']!='rear' or z['pred']['B'] is None:continue
        a,b,p,v,j=[z['pred'][tag][2] for tag in 'ABPVJ']
        z['parts_mm']=[b-p,p-j,j,b-v,v-j]
        assert max(abs(b-sum(z['parts_mm'][:3])),abs(b-(b-v+v-j+j)))<=1e-4
    c=result['groups']['tail'];d=result['groups']['full']
    result['gate']=bool(tail) and c['B']['timely1']==len(tail)>c['A']['timely1'] and d['B']['missing']==0 and d['B']['alarm']<=d['A']['alarm']
    return result

def main(g,stack):
    assert set(O.iterdir())=={REG}
    x.write(O/'START.json',dict(reg=x.sha(REG),**x.identity(),**BASE))
    assert track(np.zeros((6,51)))['fit'] is None
    reg=get('REGISTRATION')
    sig,frames,clock=freeze(g,reg);visible=x.sha(O/'VISIBLE.json')
    rows,data,steps,clk=labels(g,reg,sig)
    peak=project(g,stack,rows,data,sig)
    summary=report(rows,sig);check(g)
    x.write(O/'CASES.json',rows);resources=g.stats();resources['gpu']=True
    x.write(O/'RESULT.json',dict(status='COMPLETE',summary=summary,visible=visible,cases=x.sha(O/'CASES.json'),
        reg=x.sha(REG),start=x.sha(O/'START.json'),clock_error=max(clk,clock),frames=frames,steps=steps,fixtures=9,
        projections=2214*300*10,peak_bytes=peak,gpu_uuid=UUID,resources=resources,**x.identity(),**BASE))
    print(summary['labels'],summary['groups']['tail'],summary['gate'],x.sha(O/'RESULT.json'))
if __name__=='__main__':run(main)
