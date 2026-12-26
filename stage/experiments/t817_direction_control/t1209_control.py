"""T1209 controller."""
from t1178_control import *
from t1207_six import CASES,context,save,match,array
import numpy as np,hashlib,json
PREV=R/'t1207a_sealed_completion'
PRED=R/'t1207_sixth_direction'
PREV8=R/'t1208_cancellation'
NEW=R/'t1209e_direction_magnitude'
OUT=NEW
DOC=D/'T1209E_DIRECTION_MAGNITUDE_COMPLETION.md'
PRIOR='d68cbb0ca4bdac4c0510c28a7f43b591bcc6516968860549a356223163c591d3'
ROLES=('COLD_READ','MAIN_READ','CHECK_SEAL','INDEPENDENT','MAIN','RESULT')
EPS=1e-10
def prev_pins():
    pins={}
    for n in ('RECEIPT.sha256','SHA256.txt'):
        p=PREV/n
        assert p.is_file()
        pins[rel(p)]=sha(p)
        for line in p.read_text().splitlines():
            if len(line)>=66: pins.setdefault(line[66:],line[:64])
    verify(pins)
    assert sha(PREV/'RECEIPT.sha256')=='2c2cd42157b154b9c6aa55470da2773d92eba6fd67704faa455d20cd6e126f9d'
    assert sha(PREV8/'RECEIPT.sha256')=='1d7e3f8b206751db0dba22dbc6a0de26b6fc4d41ed7a1eade11463271d9097fb'
    return pins
def register():
    assert sha(DOC)=='a9f38477f87701a85cf3a4c28d4f2cb58b3ebf79600836e5d1504ff029b9e956'
    pins=prev_pins()
    for p in [DOC,*E.glob('t1209_*.py')]: pins[rel(p)]=sha(p)
    old=load(PREV/'REGISTRATION.json'); ids=set(map(tuple,old['retired']))
    for p in [PREV/'REGISTRATION.json',PREV/'CLOSEOUT.json',PREV/'LOCAL_READBACK.json',*PREV.glob('*_IDENTITY.json')]:
        if p.is_file():
            z=load(p);ids.add((z['pid'],z['ticks']))
    r8=load(PREV8/'REGISTRATION.json'); ids.update(map(tuple,r8['retired']))
    return pins,ids,r8['source']
def ordered(src,tag):
    keys,_,fold,h=context(src,tag)
    assert h==1220 and [len(x) for x in keys]==[648,572]
    return keys[0]+keys[1],fold
def frozen():
    assert sha(PREV8/'RECEIPT.sha256')=='1d7e3f8b206751db0dba22dbc6a0de26b6fc4d41ed7a1eade11463271d9097fb'
    assert sha(PREV/'RECEIPT.sha256')=='2c2cd42157b154b9c6aa55470da2773d92eba6fd67704faa455d20cd6e126f9d'
def inputs(tag):
    frozen()
    role='INDEPENDENT' if tag=='COLD' else 'MAIN'
    y=array(PREV8/(role+'_target.npy')); cl=array(PREV8/(role+'_classes.npy'))
    p=array(PRED/(tag+'_SIGN_old.npy')); q=array(PRED/(tag+'_SIGN_probe.npy'))
    v=cl[:,:,0]>=0
    assert y.shape==p.shape==q.shape==(1220,300) and v.shape==(1220,300)
    return y,cl,p,q,v
def sgn(x):
    return (x>EPS).astype(np.int8)-(x< -EPS).astype(np.int8)
def calculate(tag):
    y,cl,p,q,v=inputs(tag)
    sy=sgn(y); sq=sgn(q)
    direction=v&(sy!=0)&(sq!=0)&(sy!=sq)
    over2=v&(sy==sq)&(sy!=0)&(np.abs(q)>2*np.abs(y)+EPS)
    over12=v&(sy==sq)&(sy!=0)&(np.abs(q)>np.abs(y)+EPS)&~over2
    same=v&(sy==sq)&(sy!=0)
    zero=v&((sy==0)|(sq==0))
    other=same&~over2&~over12
    cat=np.zeros(v.shape,np.int8)
    cat[zero]=1;cat[direction]=2;cat[over2]=3;cat[over12]=4;cat[other]=5
    mag=np.abs(np.abs(q)-np.abs(y)); total=np.abs(q-y); dabs=total-mag
    msq=mag*mag; dsq=(q-y)*(q-y)-msq
    assert np.min(dabs[v])>=-1e-9 and np.min(dsq[v])>=-1e-9
    dec=np.stack([mag,dabs,msq,dsq],2)
    return dict(target=y,classes=cl,old=p,probe=q,valid=v,category=cat,decomp=dec)
def rows(tag,names,fold,d):
    y,cl,p,q,v=[d[k] for k in ('target','classes','old','probe','valid')]
    step=np.arange(1,301)[None,:]
    masks={'prefix':v,'endpoint':v&(step==v.sum(1,keepdims=True)),'terminal':v&(step==300)}
    for a,b in ((1,100),(101,200),(201,300)):
        w=v&(step>=a)&(step<=b); masks[f'steps_{a}_{b}']=w; masks[f'complete_{a//100}']=w&(v.sum(1,keepdims=True)==300)
    for k in range(5):masks[f'fold_{k}']=v&(fold[:,None]==k)
    if tag=='MAIN':
        f2=fold==2
        masks['f2_early']=v&f2[:,None]&(step<=200); masks['f2_late']=v&f2[:,None]&(step>200)
        masks['others_early']=v&(~f2)[:,None]&(step<=200); masks['others_late']=v&(~f2)[:,None]&(step>200)
    out={}
    for key,m in masks.items():
        ii,jj=np.where(m); n=len(ii)
        z=cl[:,:,0][ii,jj] if n else np.empty(0,np.int8)
        dec=d['decomp'][ii,jj] if n else np.empty((0,4))
        vals=np.abs((q-y)[ii,jj]) if n else np.empty(0)
        err=[[float(np.abs(y[ii,jj]).mean()),float(np.sqrt((y[ii,jj]**2).mean()))],
             [float(np.abs((p-y)[ii,jj]).mean()),float(np.sqrt(((p-y)[ii,jj]**2).mean()))],
             [float(vals.mean()),float(np.sqrt((vals**2).mean()))]]
        out[key]=dict(n=n,arms=int(np.unique(ii).size) if n else 0,trans=np.bincount(z,minlength=4).tolist(),
                      category=np.bincount(d['category'][ii,jj],minlength=6).tolist(),
                      errors=err,decomp=[float(dec[:,k].mean()) for k in range(4)] if n else [0.,0.,0.,0.])
    focus={}
    for name in CASES:
        i=names.index(name); ii=np.where(v[i])[0]; j=ii[-1]
        pref=d['decomp'][i,ii]
        focus[name]=dict(length=int(len(ii)),end=[float(y[i,j]),float(p[i,j]),float(q[i,j])],
                         endpoint_category=int(d['category'][i,j]),endpoint_decomp=d['decomp'][i,j].tolist(),
                         prefix_category=np.bincount(d['category'][i,ii],minlength=6).tolist(),
                         prefix_decomp=[float(pref[:,k].mean()) for k in range(4)],
                         prefix_errors=[[float(np.abs(y[i,ii]).mean()),float(np.sqrt((y[i,ii]**2).mean()))],
                                        [float(np.abs((p[i,ii]-y[i,ii])).mean()),float(np.sqrt(((p[i,ii]-y[i,ii])**2).mean()))],
                                        [float(np.abs((q[i,ii]-y[i,ii])).mean()),float(np.sqrt(((q[i,ii]-y[i,ii])**2).mean()))]])
    return dict(order=hashlib.sha256(json.dumps(names).encode()).hexdigest(),rows=out,focus=focus)
def do(role,tag,use_gpu):
    if use_gpu:
        import torch as t
        y=t.as_tensor(inputs(tag)[0],dtype=t.float64,device='cuda');cl=t.as_tensor(inputs(tag)[1],device='cuda')
        p=t.as_tensor(inputs(tag)[2],dtype=t.float64,device='cuda');q=t.as_tensor(inputs(tag)[3],dtype=t.float64,device='cuda');v=cl[:,:,0]>=0
        sy=t.where(y.abs()<=EPS,0.,y.sign()).to(t.int8);sq=t.where(q.abs()<=EPS,0.,q.sign()).to(t.int8)
        direction=v&(sy!=0)&(sq!=0)&(sy!=sq); over2=v&(sy==sq)&(sy!=0)&(q.abs()>2*y.abs()+EPS); over12=v&(sy==sq)&(sy!=0)&(q.abs()>y.abs()+EPS)&~over2
        same=v&(sy==sq)&(sy!=0);zero=v&((sy==0)|(sq==0));other=same&~over2&~over12
        cat=t.zeros_like(cl[:,:,0],dtype=t.int8);cat=t.where(zero,t.ones_like(cat),cat);cat=t.where(direction,t.full_like(cat,2),cat);cat=t.where(over2,t.full_like(cat,3),cat);cat=t.where(over12,t.full_like(cat,4),cat);cat=t.where(other,t.full_like(cat,5),cat)
        mag=(q.abs()-y.abs()).abs();total=(q-y).abs();dabs=total-mag;msq=mag*mag;dsq=(q-y)*(q-y)-msq
        d=dict(target=y.cpu().numpy(),classes=cl.cpu().numpy(),old=p.cpu().numpy(),probe=q.cpu().numpy(),valid=v.cpu().numpy(),category=cat.cpu().numpy(),decomp=t.stack([mag,dabs,msq,dsq],2).cpu().numpy())
    else: d=calculate(tag)
    names,fold=ordered(load(OUT/'REGISTRATION.json')['source'],tag)
    finding=rows(tag,names,fold,d)
    return d,finding
def compare(role,early):
    a,b=[load(NEW/(k+'.json')) for k in (ROLES[0:2] if early else ROLES[3:5])]
    snap={}; errors={}
    for k,z in [(ROLES[0] if early else ROLES[3],a),(ROLES[1] if early else ROLES[4],b)]:
        p=NEW/(k+'.json');snap[rel(p)]=sha(p);snap.update(z['arrays'])
    for k in ('category','decomp'):
        aa=array(NEW/((ROLES[0] if early else ROLES[3])+'_'+k+'.npy'));bb=array(NEW/((ROLES[1] if early else ROLES[4])+'_'+k+'.npy'))
        errors[k]=float(np.max(np.abs(aa.astype(float)-bb.astype(float))));assert errors[k]<=1e-9
        if k=='category':assert np.array_equal(aa,bb)
    statx=stat();match(a['findings'],b['findings'],statx)
    finish(NEW,role,'SEALED' if early else 'MATCH_DIAGNOSTIC_ONLY',comparison=statx,max_error=errors,snapshot=snap,
           findings=a['findings'] if not early else None,training_authorized=False,labels_read=True,read_other=False,
           protected_b1128=True if not early else None)
def run(role):
    out=start(role); assert out==NEW
    if role=='CHECK_SEAL': return compare(role,True)
    if role=='RESULT': return compare(role,False)
    tag='COLD' if role in ('COLD_READ','INDEPENDENT') else 'MAIN'
    gpu=role in ('MAIN_READ','MAIN')
    d,f=do(role,tag,gpu)
    pins={}
    for k in ('category','decomp'):pins.update(save(out,role,k,d[k]))
    finish(out,role,'SCORED',findings=f,arrays=pins,labels_read=True,read_other=False)
if __name__=='__main__':
    if 'STAGE_ROLE' in os.environ:
        try:run(os.environ['STAGE_ROLE'])
        except BaseException:
            put(NEW/(os.environ['STAGE_ROLE']+'_TRACE.json'),dict(**BASE,**who(),trace=traceback.format_exc()))
            raise
    else:
        launch('T1209E',NEW.name,DOC,PRIOR,register,[[k,'t1209_control.py'] for k in ROLES],
               dict(MiB=128,seconds=900,physics_limit=0,policy_queries_limit=0,optimizer_steps=0,actor_updates=0,
                    rows=1220,grid_logs=0,new_predictions=0,training_authorized=False,tolerance=1e-9,sign_zero=EPS))
