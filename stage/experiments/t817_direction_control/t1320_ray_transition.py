"""T1320. Fixed TRAIN six-packet comparisons, no endpoint or score access."""
from t1178_control import *
import math,numpy as np
B=R/'t1319_sensor_margin'
PRE='efae74a508ec6cb7211f0491f92d037a06e2cb84502412d28f4eb1f05d66172f'
ANCHOR='606cd8f42d6ac4dee73ef0b4d282d2d5a5049869760dcb8f1a0ac9a41b80b6c8'
ARMS=['D%d%s'%(i,s) for i in range(4) for s in 'pm']
def freeze():
    pins={rel(B/'RECEIPT.sha256'):ANCHOR}
    for n in ('RECEIPT.sha256','SHA256.txt'):
        verify(pins)
        pins.update({s[66:]:s[:64] for s in (B/n).read_text().splitlines()})
    verify(pins)
    reg=load(B/'REGISTRATION.json');frames=reg['source']['train_frames']
    assert len(frames)==64 and all(f in pins and '/TRAIN/' in f and f.endswith('/FRAMES.json') for f in frames.values())
    ids=reg['retired']+[[x['pid'],x['ticks']] for x in map(load,[B/'REGISTRATION.json',B/'CLOSEOUT.json',*B.glob('*IDENTITY.json')])]
    return pins,ids,dict(train_frames=frames,parent=ANCHOR,states=['below_both','query_cap','candidate_cap','cap_both'],
        single=['initial','same_side','entry','opposite'],angles=[-135+270*i/47 for i in range(48)])
def scalar(q,j):
    count=[0]*4;val=[0.]*4;tc=[0]*16;tv=[0.]*16;uc=[0]*4;uv=[0.]*4
    raw=np.zeros((6,48))
    for b in range(48):
        for t in range(6):
            x=q[t][b];y=j[t][b]
            s=int(x==1.)+2*int(y==1.)
            v=((1.-x)-(1.-y))**2/59
            raw[t,b]=v;count[s]+=1;val[s]+=v/6
            if s in (1,2):
                a=0 if not t else 1 if last==s else 2 if last in (0,3) else 3
                uc[a]+=1;uv[a]+=v/6
            if t:
                p=last*4+s
                tc[p]+=1;tv[p]+=(v-u)*(6-t)/6
            last=s;u=v
    return raw,dict(count=count,val=val,tc=tc,tv=tv,uc=uc,uv=uv)
def gpu(x):
    import torch as t
    z=t.tensor(x,dtype=t.float64,device='cuda')
    q=z[:,None];v=z[None,:]
    flag=(q>=1.).long()+2*(v>=1.).long()
    D=(q-v).square()/59.
    f0=flag[:,:,:-1];f1=flag[:,:,1:]
    pair=f0*4+f1
    delta=D.diff(dim=2)*t.arange(5,0,-1,device=z.device,dtype=z.dtype)[None,None,:,None]/6.
    prev=t.cat([t.full_like(flag[:,:,:1],-1),f0],2)
    category=t.where(prev<0,0,t.where(flag==prev,1,t.where((prev==0)|(prev==3),2,3)))
    category=t.where((flag==1)|(flag==2),category,-1)
    def tab(key,value,n):
        mask=key[...,None]==t.arange(n,device=z.device)
        return mask.sum((2,3)).cpu().numpy(),(mask*value[...,None]).sum((2,3)).cpu().numpy()
    c,a=tab(flag,D/6.,4);ct,at=tab(pair,delta,16);cu,au=tab(category,D/6.,4)
    return D.cpu().numpy(),{key:arr for key,arr in zip(('count','val','tc','tv','uc','uv'),(c,a,ct,at,cu,au))}
def fixture(ind):
    q=np.ones((6,48));a=q.copy();b=q.copy()
    a[:,0]=[.5,1.,1.,.1,.1,1.]
    b[:,0]=[.5,.3,.2,1.,.1,1.]
    a[:,1]=.25;b[:,1]=.75
    both=[q,a,b]
    if not ind:v,g=gpu(both)
    def run(i,j):
        if ind:return scalar(both[i],both[j])
        return v[i,j],{k:x[i,j].tolist() for k,x in g.items()}
    d,h=run(0,0)
    assert h['count']==[0,0,0,288] and h['tc'][15]==240 and not d.any()
    d,h=run(1,2)
    assert h['count']==[8,2,1,277] and h['uc']==[0,1,1,1]
    assert all(h['tc'][p]>0 for p in (0,1,5,6,8,3,15))
    assert abs(sum(h['tv'])-(d.sum()/6.-d[0].sum()))<1e-12
def route(out,ind):
    fixture(ind)
    frames=load(out/'REGISTRATION.json')['source']['train_frames']
    p=load(B/('INDEPENDENT.json' if ind else 'MAIN.json'))['evidence']
    assert not p['missing']
    errors=[];edges={};contrasts={}
    for arm in ARMS:
        rays=[]
        for i in range(8):
            k='F%02d_'%i+arm
            rows=load(ROOT/frames[k])['frames'][:6]
            assert len(rows)==6 and [s['step'] for s in rows]==[0,100,200,300,400,500]
            a=[s['packet'][:48] for s in rows]
            assert all(len(r)==48 and all(0<=x<=1 for x in r) for r in a)
            rays.append(a)
        if not ind:raw,tab=gpu(rays)
        for i in range(8):
            k='F%02d_'%i+arm
            ref=p['data'][k];win=ref['winner'];arr={};edge={};matches={}
            for j in range(8):
                if i==j:continue
                if ind:d,e=scalar(rays[i],rays[j])
                else:d=raw[i,j];e={n:v[i,j].tolist() for n,v in tab.items()}
                assert sum(e['count'])==288 and sum(e['tc'])==240 and sum(e['uc'])==sum(e['count'][1:3])
                assert e['val'][3]==0.
                errors.extend([abs(sum(e['val'])-d.sum()/6.),abs(sum(e['tv'])+d[0].sum()-d.sum()/6.),
                      abs(sum(e['uv'])-sum(e['val'][1:3]))])
                arr[j]=d;edge[str(j)]=e
            for key,old in ref['comparisons'].items():
                j=int(key);diff=arr[j]-arr[win]
                before=np.array(old['terms'][0][5:])
                errors.append(float(np.abs(diff.sum(1)-before).max()))
                if ind:
                    angle=[math.fsum(diff[:,b])/6 for b in range(48)]
                    gross=math.fsum(abs(v) for v in diff.ravel())/6
                else:
                    angle=(arr[j].mean(0)-arr[win].mean(0)).tolist()
                    gross=float(np.abs(diff).sum()/6)
                errors.append(abs(sum(angle)-before.mean()))
                matches[key]=dict(angle=angle,gross=gross,first=float(before[0]),margin=float(before.mean()))
            assert len(matches)==6
            contrasts[k]=dict(winner=win,runner=ref['runner'],old=ref['old'],matches=matches)
            edges[k]=edge
    assert len(contrasts)==64 and max(errors)<1e-10
    return dict(edges=edges,contrasts=contrasts,error=float(max(errors)))
def report(out):
    a,b=[load(out/(n+'.json'))['evidence'] for n in ('INDEPENDENT','MAIN')]
    errs=[];rows={};all_tests=[]
    for k,x in a['contrasts'].items():
        y=b['contrasts'][k]
        assert all(x[z]==y[z] for z in ('winner','old','runner')) and set(x['matches'])==set(y['matches'])
        edges=a['edges'][k];winner=edges[str(x['winner'])]
        for j,e in edges.items():
            f=b['edges'][k][j]
            for t in ('count','tc','uc'):assert e[t]==f[t]
            for t in ('val','tv','uv'):errs.append(float(np.abs(np.subtract(e[t],f[t])).max()))
        values={}
        for j,d in x['matches'].items():
            for t in d:errs.append(float(np.abs(np.subtract(d[t],y['matches'][j][t])).max()))
            state=np.subtract(edges[j]['val'],winner['val'])
            ch=np.subtract(edges[j]['tv'],winner['tv']).reshape(4,4)
            single=float(state[1]+state[2]);two=float(state[0])
            stay=float(ch.trace());switch=float(ch.sum()-stay)
            shift=d['margin']-d['first']
            errs.extend([abs(switch+stay-shift),abs(single+two-d['margin'])])
            mag=list(map(abs,d['angle']));ids=sorted(range(48),key=lambda t:(-mag[t],t))
            net=math.fsum(mag)
            top=math.fsum(mag[t] for t in ids[:4])/net if net>1e-12 else None
            tests=[single>abs(two)+1e-12,abs(switch)>abs(stay)+1e-12 and abs(shift)>1e-12 and switch*shift>0,
                    None if top is None else top>=.5]
            values[j]=dict(below_both=two,one_cap=single,first=d['first'],margin=d['margin'],switch=switch,stay=stay,
                net_L1=net,gross_L1=d['gross'],top4_share=top,beams=ids[:4],tie=abs(mag[ids[3]]-mag[ids[4]])<=1e-12,
                tests=tests)
            all_tests.append(tests)
        rows[k]=dict(winner=x['winner'],runner=x['runner'],old=x['old'],values=values)
    runner=[r['values'][str(r['runner'])] for r in rows.values()]
    changed=[r['values'][str(r['old'])] for r in rows.values() if r['winner']!=r['old']]
    focus=[r['values'][str(r['runner'])] for k,r in rows.items() if k.startswith('F04_')]
    def counts(tests):
        return dict(n=len(tests),passed=[sum(row[i] is True for row in tests) for i in range(3)],
           unknown=sum(None in z for z in tests),joint=sum(all(z) for z in tests))
    assert len(all_tests)==384 and len(focus)==8 and len(changed)==19 and max(errs)<1e-10
    return dict(contrasts=rows,all_pairs=counts(all_tests),runner=counts([z['tests'] for z in runner]),
        previous=counts([z['tests'] for z in changed]),F04=counts([z['tests'] for z in focus]),
        hypothesis=all(all(z['tests']) for z in focus),max_error=max(a['error'],b['error'],max(errs)))
if __name__=='__main__':
    role=os.environ.get('STAGE_ROLE')
    if role is None:
        launch('T1320','t1320_ray_transition',D/'T1320_RAY_TRANSITION.md',PRE,freeze,
             [[r,Path(__file__).name] for r in ('INDEPENDENT','MAIN','RESULT')],dict(MiB=32,episodes=0,updates=0,TRAIN_only=True,comparisons=384))
    else:
        out=start(role)
        if role=='RESULT':finish(out,role,'OFFLINE_ONLY',**report(out))
        else:
            assert role in ('INDEPENDENT','MAIN')
            finish(out,role,'FIXED_BEAMS',evidence=route(out,role=='INDEPENDENT'))
