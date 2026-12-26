"""Post hoc attribution of the box component of the fixed-time gap difference."""
import numpy as np,json,sys,gzip,itertools,math,time,traceback
from pathlib import Path
import t1091_r1_exporter as x
from t1126_prefix import O,H,root,save,rel
M=x.V1/'assets/phase10_original_scene.mjb'
def register(g):
    src=x.read(O/'INDEPENDENT.json');assert src['status']=='PASS_RECOMPUTATION'
    files=[x.DOC/'T1126_POSE_NOTE.md',Path(__file__).resolve(),x.HERE/'t1126_attribution_audit.py',M,
       O/'REGISTRATION.json',O/'INDEPENDENT.json',O/'CASES.json',O/'RESULT.json',H/'REGISTRATION.json']
    main=x.read(O/'REGISTRATION.json')
    assert x.sha(M)==x.read(H/'REGISTRATION.json')['sources'][rel(M)]
    assert x.sha(O/'CASES.json')==src['sha']['CASES.json']
    cases=x.read(O/'CASES.json')
    chosen={}
    for i,n in enumerate(main['names']):
        if cases[n]['natural']!='rear':continue
        g.check()
        poses=O/(n+'.npz')
        raw=root(H,i,n)/'ticks.jsonl.gz'
        assert x.sha(raw)==main['pins'][rel(raw)] and x.sha(poses)==src['pose_archive_sha'][n]
        files.extend([poses,raw]);chosen[n]=rel(raw)
    assert len(chosen)==14 and sum(cases[n]['width']=='wide' for n in chosen)==6
    save(O/'ATTR_PLAN.json',dict(pins={rel(p):x.sha(p) for p in files},chosen=chosen,post_hoc=True,
        cap=dict(raw=25200,attributed=1520,subsets=8,seconds=210,physics=0),resource=g.stats(),**x.identity(),**x.BASE))

def main(g):
    reg=x.read(O/'ATTR_PLAN.json')
    for k,h in reg['pins'].items():assert x.sha(x.ROOT/k)==h,k
    import mujoco as mj
    model=mj.MjModel.from_binary_path(str(M))
    geom=model.geom('chassis_collision').id
    assert int(model.geom_type[geom])==6 and np.all(model.geom_pos[geom]==0)
    half=model.geom_size[geom,:2]*1000
    assert np.allclose(half,[430.,270.])
    cards=x.read(H/'REGISTRATION.json')['cards'];cases=x.read(O/'CASES.json')
    inputs=[];meta=[];count=0
    for name,path in reg['chosen'].items():
        g.check()
        card=cards[name]
        with gzip.open(x.ROOT/path,'rt') as stream:t=list(map(json.loads,stream))
        count+=len(t);assert count<=25200
        with np.load(O/(name+'.npz'),allow_pickle=False) as a:
            for tag,p,start in [('early',1,750),('late',0,1275)]:
                if not cases[name]['windows'][tag]['complete']:continue
                stop=start+75
                sl=slice(start-1,stop)
                q=np.array([z['qpos'][:7] for z in t[sl]])
                human=np.array(card['origin'][p])+np.arange(start,stop+1)[:,None]*.002*np.array(card['velocity'][p])
                ang=np.arctan2(2*(q[:,4]*q[:,5]+q[:,3]*q[:,6]),1.-2*(q[:,5]**2+q[:,6]**2))
                dx,dy=((human-q[:,:2])*1000).T
                xyz=np.stack([np.cos(ang)*dx+np.sin(ang)*dy,-np.sin(ang)*dx+np.cos(ang)*dy],axis=1)
                values=np.c_[xyz,a['pose'][sl,:3],np.full(76,card['radius'][p]*1000),a['gap_L_mm'][sl,p],a['gap_H_mm'][sl,p]]
                assert values.shape==(76,8)
                inputs.append(values)
                meta.append((name,tag,start))
    z=np.vstack(inputs)
    assert len(z)==1520
    from t1098_fit import Device
    dev=Device(g);T=dev.t
    a=dev.tensor(z);d=dev.tensor(half)
    bits=dev.tensor([[(j>>m)&1 for m in range(3)] for j in range(8)])
    qs=a[:,None,2:5]*bits
    u,v=(a[:,None,:2]-qs[:,:,:2]).unbind(2)
    yaw=T.deg2rad(qs[:,:,2]);cos=T.cos(yaw);sin=T.sin(yaw)
    b=T.stack([cos*u+sin*v,-sin*u+cos*v],2).abs()-d
    pts=T.linalg.vector_norm(b.clamp_min(0),dim=2)+b.amax(2).clamp_max(0)-a[:,None,5]
    attr=T.zeros((len(a),3),device=dev.dev,dtype=T.float64)
    for order in itertools.permutations(range(3)):
        j=0
        for k in order:
            nxt=j+(1<<k)
            attr[:,k]+=(pts[:,nxt]-pts[:,j])/6
            j=nxt
    diff=a[:,6]-a[:,7];box=pts[:,7]-pts[:,0]
    err=float((attr.sum(1)-box).abs().max().item());assert err<1e-8
    cols=T.cat([a[:,6:],attr,box[:,None],diff[:,None],(diff-box)[:,None]],1).cpu().numpy()
    casesout={};wide=[]
    for k,(n,tag,first) in enumerate(meta):
        w=cols[k*76:(k+1)*76]
        low=int(w[:,0].argmin())
        casesout.setdefault(n,{})[tag]=dict(min_step=first+low,at_min=w[low].tolist(),mean=w.mean(0).tolist())
        if tag=='early' and cases[n]['width']=='wide':wide.append(n)
    assert len(wide)==6
    groups={}
    for side in (0,1):
        names=[n for n in wide if cards[n]['mirror']==side]
        part=[cases[n]['projection'] for n in names]
        groups[str(side)]=dict(names=names,inside_but_unsafe=sum(v['inside_but_actual_unsafe'] for v in part),
            outside_but_safe=sum(v['outside_but_actual_safe'] for v in part),steps=sum(v['n'] for v in part),
            inside=sum(v['inside'] for v in part),outside=sum(v['outside'] for v in part),unresolved=sum(v['undecided'] for v in part),
            early_medians=np.median([casesout[n]['early']['at_min'] for n in names],0).tolist())
    with (O/'ATTR_ARRAYS.npz').open('xb') as f:np.savez_compressed(f,columns=cols,subsets=pts.cpu().numpy())
    save(O/'ATTR.json',dict(cases=casesout,order=meta,groups=groups,raw_rows=count,times=len(cols),array_sha=x.sha(O/'ATTR_ARRAYS.npz'),
          fields=['L_mm','H_mm','longitudinal','lateral','yaw','box_difference','actual_difference','residual'],
          residual_abs_mm=[np.median(abs(cols[:,-1])),np.max(abs(cols[:,-1]))],efficiency_error_mm=err,resource=dev.summary(),
          physics=0,static=0,post_hoc=True,**x.identity(),**x.BASE))
    print('attributed',count,len(cols),dev.dev,err)
if __name__=='__main__':
    with x.locked():
        try:
            g=x.Guard()
            if sys.argv[1]=='register':register(g)
            else:
                assert sys.argv[1]=='readout'
                x.write(O/'ATTR_START.json',x.identity())
                main(g)
        except BaseException:
            x.write(O/f'ATTR_FAIL_{time.time_ns()}.json',dict(error=traceback.format_exc(),**x.identity(),**x.BASE))
            raise
