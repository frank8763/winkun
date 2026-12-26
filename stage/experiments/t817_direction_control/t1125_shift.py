"""Offline forward-translation certificates for the T1124 H arm. No integration or policy call."""
from pathlib import Path
import gzip,json,math,sys,traceback,time
from contextlib import ExitStack
from unittest.mock import patch
import numpy as np
import t1091_r1_exporter as x

S=x.RUNS/'t1124_two'
O=x.RUNS/'t1125_shift'
P=x.DOC/'T1125_SHIFT_PROTOCOL.md'
M=x.V1/'assets/phase10_original_scene.mjb'
REG=O/'REGISTRATION.json'
EPS=1.e-8
def key(p):return str(p.relative_to(x.ROOT))
def save(p,obj):
    data=json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False,indent=2,
               default=lambda v:v.item() if isinstance(v,np.generic) else (_ for _ in ()).throw(TypeError(type(v))))+'\n'
    assert sum(f.stat().st_size for f in O.iterdir())+len(data.encode())<32*2**20
    with p.open('x') as f:f.write(data)

def register(g):
    assert not O.exists()
    receipt=x.read(S/'LOCAL_READBACK.json')
    assert receipt['status']=='PASS_LOCAL_READBACK' and receipt['sha256_list']==x.sha(S/'SHA256.txt')
    for line in (S/'RECEIPT.sha256').read_text().splitlines():
        h,p=line.split('  ',1)
        assert x.sha(x.ROOT/p)==h
    for pid,tick in receipt['retired_pid_startticks']+[[receipt['pid'],receipt['ticks']]]:
        f=Path(f'/proc/{pid}/stat')
        if f.exists():assert int(f.read_text().rsplit(')',1)[1].split()[19])!=tick
    deps=[P,Path(__file__).resolve(),x.HERE/'t1125_independent.py',x.HERE/'t1091_r1_exporter.py',
          x.HERE/'t1093_gpu.py',x.HERE/'t1098_fit.py',x.HERE/'t1098_data.py',
          x.EX/'retention_memory/resource_isolation.py',x.EX/'night_20261130_1201/stage1130_resources.py',
          S/'LOCAL_READBACK.json',S/'SHA256.txt',S/'RECEIPT.sha256']
    saved={k:h for h,k in (s.split('  ',1) for s in (S/'SHA256.txt').read_text().splitlines())}
    sources=[S/n for n in ('REGISTRATION.json','split_manifest.json','cold/RESULT.json','analysis/CASES.json',
            'analysis/INDEPENDENT.json','analysis/RESULT.json','SERVICE_EXIT.json')]+[M,x.DOC/'T1124_TWO_REPORT.md']
    for p in sources:assert saved[key(p)]==x.sha(p)
    reg=x.read(S/'REGISTRATION.json')
    assert reg['sources'][key(M)]==x.sha(M)
    assert x.read(S/'cold/RESULT.json')['status']=='PASS' and x.read(S/'analysis/INDEPENDENT.json')['status']=='PASS_RECOMPUTATION'
    cases=x.read(S/'analysis/CASES.json');cards=reg['cards']
    assert len(cards)==32 and len({c['family'] for c in cards.values()})==8
    selected={}
    for i,n in enumerate(sorted(cards)):
        g.check()
        c=cards[n]
        assert x.partition(c['layout'])==c['split']=='TRAIN'
        v=cases[n]
        if v['B0']['hit']==None:continue
        b=v['H']
        group='rear' if v['B0']['hit']==1 else 'front'
        ep=S/'physical'/f'slot{i%16}'/(n+'-B0')
        for f in (ep/'ticks.jsonl.gz',ep/'DONE.json'):
            assert saved[key(f)]==x.sha(f)
            sources.append(f)
        selected[n]=dict(group=group,width=c['group'],speed=c['speed'],source=key(ep),first=min(t for t in b['first'] if t),
                    meeting=b['meeting_step'],steps=b['steps'],hit=b['hit'])
    assert len(selected)==18 and sum(v['group']=='rear' for v in selected.values())==14
    assert sum(v['group']=='rear' and v['width']=='wide' for v in selected.values())==6
    pins={key(p):x.sha(p) for p in deps+sources}
    O.mkdir()
    save(REG,dict(pins=pins,selected=selected,split='T1124 seen TRAIN, H only',part_count=26,
        budget=dict(wall_per_stage=210,bytes=32*2**20,old_ticks_per_path=32400,static_per_path=32400,physics=0),
        margin_m=.05,guard_m=EPS,directions='k*pi/128, k=-63..63, both longitudinal signs and two lateral supports',
        registration=g.stats(),**x.identity(),**x.BASE))

def compute(dev,centers,rot,types,sizes,human,radii):
    # centers in body yaw coordinates, z absolute. rot maps local 3D axes into horizontal yaw axes and z.
    t=dev.t
    C=dev.tensor(centers);Q=dev.tensor(rot);S0=dev.tensor(sizes);P0=dev.tensor(human)
    kinds=t.as_tensor(types,dtype=t.int64,device=dev.dev)
    size=S0[None,:,:];rad=dev.tensor(radii)
    zrot=Q[:,:,2,:].abs()
    height=t.where(kinds==6,(zrot*size).sum(-1),t.where(kinds==5,
        t.linalg.vector_norm(zrot[:,:,:2],dim=-1)*size[:,:,0]+zrot[:,:,2]*size[:,:,1],
        size[:,:,0]+(kinds==3)*zrot[:,:,2]*size[:,:,1]))
    relevant=(C[:,:,2]-height<=.55+EPS)&(C[:,:,2]+height>=-.05-EPS)
    # Inscribe a centered horizontal rectangle in the projected middle face of the chassis.
    A=Q[:,0,:2,:2]
    assert types[0]==6
    midheight=(zrot[:,0,:2]*size[:,0,:2]).sum(1)
    valid=(C[:,0,2]-midheight>=0)&(C[:,0,2]+midheight<=.5)&(t.linalg.det(A).abs()>1e-7)
    inv=t.linalg.inv(t.where(valid[:,None,None],A,t.eye(2,device=dev.dev,dtype=t.float64)))
    ctr=(inv@C[:,0,:2,None]).squeeze(2).abs()
    b=size[:,0,:2]
    scale=((b-ctr)/(inv.abs()@b[0])).amin(1).clamp(max=1)
    valid=valid&(scale>0)&(P0[:,0,0]>0)&(P0[:,1,0]<0)
    half=b*scale[:,None]
    r=rad+.05-EPS
    dy=(P0[:,:,1].abs()-half[:,1,None]).clamp_min(0)
    inside=t.where(dy<r,half[:,0,None]+(r*r-dy*dy).clamp_min(0).sqrt(),0.)
    theta=t.arange(-63,64,dtype=t.float64,device=dev.dev)*(math.pi/128)
    cos,sin=t.cos(theta),t.sin(theta)
    outside=[];limiting=[]
    lateral=Q[:,:,1,:].abs()
    yhalf=t.where(kinds==6,(lateral*size).sum(-1),t.where(kinds==5,
          t.linalg.vector_norm(lateral[:,:,:2],dim=-1)*size[:,:,0]+lateral[:,:,2]*size[:,:,1],
          size[:,:,0]+(kinds==3)*lateral[:,:,2]*size[:,:,1]))
    for j,sgn in enumerate([1.,-1.]):
        dx=sgn*cos
        d=t.stack((dx,sin))
        # Shape support in each separating direction, including tilted cylinders.
        proj=Q[:,:,:2,:].transpose(-1,-2)@d
        size3=size[:,:,:,None]
        ext=t.where((kinds==6)[None,:,None],(proj.abs()*size3).sum(2),
             t.where((kinds==5)[None,:,None],t.linalg.vector_norm(proj[:,:,:2],dim=2)*size3[:,:,0]+proj[:,:,2].abs()*size3[:,:,1],
                     size3[:,:,0]+(kinds==3)[None,:,None]*proj[:,:,2].abs()*size3[:,:,1]))
        dy0=C[:,:,1]-P0[:,j,1,None]
        r0=rad[j]+.05+EPS
        cap=((ext+dy0[:,:,None]*sin+r0)/cos).amin(2)+sgn*C[:,:,0]
        cut=(dy0.abs()<=yhalf+r0)&relevant
        width,ids=t.where(cut,cap,-t.inf).max(1)
        outside.append(width.clamp_min(EPS))
        limiting.append(t.where(width>EPS,ids,-1))
    # columns are necessary left/right, sufficient left/right, in metres.
    result=t.stack([P0[:,1,0]+inside[:,1],P0[:,0,0]-inside[:,0],P0[:,1,0]+outside[1],P0[:,0,0]-outside[0]],1)
    vals=result.cpu().numpy()
    mask=valid.cpu().numpy()
    assert np.isfinite(vals).all() and (vals[mask,0]<=vals[mask,2]+1e-10).all() and (vals[mask,1]>=vals[mask,3]-1e-10).all()
    return vals,mask,t.stack(limiting,1).cpu().numpy()

def controls(dev):
    p=np.array([[[.75,0],[-.73,0]],[[.69,0],[-.69,0]],[[.68,0],[-.80,0]],[[.1,.7],[-.12,-.7]]])
    out,ok,_=compute(dev,np.tile([[[0,0,.2]]],(4,1,1)),np.tile(np.eye(3),(4,1,1,1)),np.array([6]),np.array([[.43,.27,.10]]),p,[.22,.22])
    assert ok.all() and out[0,2]<0<out[0,3] and out[1,0]>out[1,1] and out[2,2]<out[2,3]<0 and out[3,2]<0<out[3,3]
    assert np.max(np.abs(out[:3,:2]-[[-.03,.05],[.01,-.01],[-.10,-.02]]))<2e-8
    return out.tolist()

def outcome(b,v,first,positive):
    z=b.copy()
    if positive:z[:,[0,2]]=np.maximum(z[:,[0,2]],0)
    label=np.where(~v,3,np.where(z[:,0]>z[:,1],0,np.where(z[:,2]<=z[:,3],1,2)))
    fail=np.flatnonzero(label==0)
    mn=z[v]
    state='impossible' if len(fail) else 'invalid' if not v.all() else 'undecided' if (label==2).any() else 'feasible'
    ret=dict(pointwise=state,counts=np.bincount(label,minlength=4).tolist(),first_impossible=int(fail[0]+first) if len(fail) else None)
    if not len(mn):return dict(**ret,constant='invalid')
    bounds=[float(mn[:,j].min() if j%2 else mn[:,j].max()) for j in range(4)]
    const='impossible' if bounds[0]>bounds[1] else 'invalid' if not v.all() else 'feasible' if bounds[2]<=bounds[3] else 'undecided'
    return dict(**ret,constant=const,window_bounds_m=bounds,
        extrema_steps=[int(first+np.flatnonzero(v)[mn[:,j].argmin() if j%2 else mn[:,j].argmax()]) for j in range(4)],
        worst_width_m=[float((mn[:,j+1]-mn[:,j]).min()) for j in (0,2)])

def main(g,stack):
    import mujoco as mj
    from t1098_fit import Device
    def blocked(*a,**k):raise RuntimeError('No integration')
    for f in ['mj_step','mj_step1','mj_step2']:stack.enter_context(patch.object(mj,f,blocked))
    auth=x.read(REG)
    for k,h in auth['pins'].items():
        g.check();assert x.sha(x.ROOT/k)==h,k
    cards=x.read(S/'REGISTRATION.json')['cards']
    model=mj.MjModel.from_binary_path(str(M));d=mj.MjData(model)
    person=model.geom('real_circle_obs_0').id
    ids=[i for i in range(model.ngeom) if model.geom_bodyid[i] and (model.geom_contype[i]&model.geom_conaffinity[person] or model.geom_contype[person]&model.geom_conaffinity[i])]
    assert len(ids)==26 and ids[0]==model.geom('chassis_collision').id
    assert set(model.geom_type[ids])=={2,3,5,6}
    dev=Device(g);tests=controls(dev)
    nrows=steps=0;allcases={}
    for name,v in auth['selected'].items():
        dev.check()
        card=cards[name];ep=x.ROOT/v['source']
        with gzip.open(ep/'ticks.jsonl.gz','rb') as f:rows=[json.loads(s) for s in f]
        nrows+=len(rows)
        assert nrows<=32400 and len(rows)==v['steps'] and rows[-1]['status']==('collision' if v['hit']!=None else 'timeout')
        assert v['first']==next(z['step'] for z in rows if min(z['gap'])<.05)
        begin=v['first'];end=min(v['meeting']+300,len(rows)-int(v['hit']!=None))
        assert begin<=end
        bounds=[];masks=[];active=[]
        for start in range(begin,end+1,256):
            dev.check()
            pp=[];rr=[];hh=[]
            for j in range(start,min(end+1,start+256)):
                g.check()
                row=rows[j-1]
                assert row['step']==j and row['status']=='running' and abs(row['time']-.002*j)<1e-10
                d.qpos[:]=row['qpos'];mj.mj_forward(model,d)
                steps+=1
                assert d.time==0 and steps<=32400
                x0,y0=d.geom_xmat[ids[0]].reshape(3,3)[:2,0]
                norm=math.hypot(x0,y0)
                assert norm>1e-8
                basis=np.array([[x0/norm,y0/norm,0],[-y0/norm,x0/norm,0],[0,0,1.]])
                center=np.r_[d.qpos[:2],0]
                pp.append((d.geom_xpos[ids]-center)@basis.T)
                rr.append(basis@d.geom_xmat[ids].reshape(-1,3,3))
                h=np.asarray(card['origin'][:2])+.002*j*np.asarray(card['velocity'][:2])
                hh.append((h-center[:2])@basis[:2,:2].T)
            batch,ok,idp=compute(dev,np.asarray(pp),np.asarray(rr),model.geom_type[ids].astype(np.int64),model.geom_size[ids],np.asarray(hh),card['radius'][:2])
            bounds.append(batch);masks.append(ok);active.append(idp)
        B=np.concatenate(bounds);V=np.concatenate(masks);I=np.concatenate(active)
        with (O/(name+'.npz')).open('xb') as f:np.savez_compressed(f,step=np.arange(begin,end+1),bounds_m=B,valid=V,front_rear_part=np.r_[ids,-1][I])
        allcases[name]=dict(**v,end=end,complete=end==v['meeting']+300,count=len(B),forward=outcome(B,V,begin,True),signed=outcome(B,V,begin,False))
    save(O/'RESULT.json',dict(status='COMPUTED',cases=allcases,raw_ticks=nrows,static_calls=steps,physics=0,parts=ids,
        column_order=['necessary_lower','necessary_upper','sufficient_lower','sufficient_upper'],
        counts_order=['impossible','feasible','undecided','invalid'],controls=tests,resources=dev.summary(),
        prereg_sha=x.sha(REG),actor_gate='NO-GO',**x.identity(),**x.BASE))
    print('computed',steps,nrows,dev.dev,flush=True)

if __name__=='__main__':
    with x.locked(),ExitStack() as stack:
        try:
            g=x.Guard()
            if sys.argv[1]=='register':register(g)
            else:
                assert sys.argv[1]=='readout' and not (O/'START.json').exists()
                save(O/'START.json',dict(**x.identity(),prereg_sha=x.sha(REG)))
                main(g,stack)
        except BaseException:
            if O.is_dir():save(O/f'FAIL_{time.time_ns()}.json',dict(error=traceback.format_exc(),**x.identity(),**x.BASE))
            raise
