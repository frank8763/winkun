"""Second outcome computation. CUDA block incidence, channel projection and progress substitution."""
from t1195s_sources import *
import torch as t
def gpu(x):return t.as_tensor(x,dtype=t.float64,device='cuda')
def check(a,b):
    assert a.shape==b.shape and (a-b).abs().max().item()<=1e-9,(a.shape,b.shape)
def unpack(m):
    truth=m[:,:4];terms=m[:,4:10];scores=m[:,10:]
    design=gpu([[1,1,0,1,1,0],[1,0,1,1,1,0],[1,1,0,1,0,1],[1,0,1,1,0,1]])
    check(terms@design.T,scores)
    post=scores+(truth[:,:1]-terms[:,:1])
    check(post[:,3],post[:,1]+post[:,2]-post[:,0])
    raw=[z.tolist() for z in (truth,truth.sum(1),terms,scores,post)]
    return [dict(truth=u,G=g,terms=p,q=q,exactP=qp) for u,g,p,q,qp in zip(*raw,strict=True)]
def run():
    out=start('MAIN')
    f,blocks,c,w,e=labels(out,'MAIN')
    ns=sorted(f['arms']);ids={n:i for i,n in enumerate(ns)};ks=sorted(blocks)
    ix=t.tensor([[ids[n] for n in blocks[k]] for k in ks],device='cuda')
    ten=gpu([c['arms'][n]['ten'] for n in ns])
    A=t.zeros((10,4),device='cuda',dtype=t.float64)
    A[:,2]=1.;A[[0,1,5],2]=0.;A[[0,1,5],[0,1,3]]=1.
    truth=ten@A
    check(truth.sum(1),gpu([e['arms'][n]['actual'][2] for n in ns]))
    terms=gpu([f['arms'][n]['terms'] for n in ns])
    scores=gpu([f['arms'][n]['scores'] for n in ns])
    orig=gpu([c['arms'][n]['rows'] for n in ns])
    check(truth,t.cat((orig[:,0,:10].sum(1,keepdim=True),orig[:,0,10:13]),1))
    check(terms[:,[0,1,3,4]],t.cat((orig[:,2,:10].sum(1,keepdim=True),orig[:,2,10:13]),1))
    full=t.cat((truth,terms,scores),1)
    arms=dict(zip(ns,unpack(full),strict=True))
    for n in ns:
        z=c['arms'][n];v=f['arms'][n];T,L=z['clock'][:2]
        assert [T,L]==[e['arms'][n]['T'],e['arms'][n]['L']] and L==v['L']
        assert w['rows'][n][:2]==[500+T,z['event']]
        assert z['ten'][5]==(-12. if z['event']!='none' else 0.)
        assert T==400 or z['event']!='none'
        front,rear=[x if x>0 else 401 for x in v['first']]
        m=min(front,rear)
        event='none' if m>400 else ('both' if front==rear else 'front' if front<rear else 'rear')
        assert event==v['event'] and (m if m<=400 else 0)==v['step']
        arms[n].update(T=T,event=z['event'],actual_first=T if z['event']!='none' else 0,
               forecast_first=v['step'],forecast_event=event,observable=event if m<=T else 'none',fold=v['fold'])
    J=gpu([[-1,1,0,0],[-1,0,1,0],[-1,0,0,1],[0,-1,1,0],[0,-1,0,1],[0,0,-1,1],[1,-1,-1,1]])
    v=J@full[ix]
    keys=[k+':'+s for k in ks for s in SIDES]
    pairs=v[:,:6].reshape(-1,14);group=v[:,6]
    check((J[:6]@ten[ix]).reshape(-1,10),gpu([w['pairs'][k][4] for k in keys]))
    check(pairs[:,4:],gpu([f['pairs'][k] for k in keys]))
    check(group[:,4:],gpu([f['inter'][k] for k in ks]))
    check(pairs[:,:4].sum(1),gpu([w['pairs'][k][1][0] for k in keys]))
    check(t.stack([pairs[:,:4].sum(1),pairs[:,10]],1),gpu([[e['pairs'][k]['values'][i] for i in [0,2]] for k in keys]))
    check(t.stack([group[:,:4].sum(1),group[:,10]],1),gpu([[c['blocks'][k]['q'][i] for i in [0,2]] for k in ks]))
    for key in keys:
        expected=[blocks[key[:-3]][int(i)] for i in key[-2:]]
        assert w['pairs'][key][0]==e['pairs'][key]['arms']==expected
    charts=dict(zip(keys,unpack(pairs),strict=True))
    steer=[k for k in keys if k.endswith(('01','23'))]
    check(gpu([[charts[k]['G'],charts[k]['q'][0],charts[k]['exactP'][0]] for k in steer]),
        gpu([[c['pairs'][k]['q'][0],c['pairs'][k]['q'][2],c['pairs'][k]['q'][2]-sum(c['pairs'][k]['errors'][1][:10])] for k in steer]))
    finish(out,'MAIN','CUDA_FACTORIAL_AUDIT',device=t.cuda.get_device_name(),gate=sha(out/'CHECK.json'),
           findings=dict(arms=arms,pairs=charts,inter=dict(zip(ks,unpack(group),strict=True))))
if __name__=='__main__':run()
