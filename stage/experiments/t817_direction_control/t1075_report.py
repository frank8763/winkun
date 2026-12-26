"""Offline S7 and numerical reconciliation. No fitting or simulator calls."""
from pathlib import Path
import sys,hashlib,tempfile,subprocess,zipfile,io,fcntl,json,time,os
import numpy as np
from t1071_reader import t,s,R,D,E,guard,_sha,_receipt,_retired,read,workers
from t1074_resources import ledger
import t1075_reproduce as repro
H=R/'t1074_separate'
V=R/'t1075_motion'
P=R/'t1075_paper'
ZIP=D/'T1075_Supplement_S7.zip'
FIG=D/'T1075_MOTION.png'
KEYS=('B','S','I','J')
CASES=('I','mean','difference','both','early','late','tail')
PIN=[(H,'T1074_SEPARATE','42eb0861ed8939701755b6c9bd7b101ccac9d5af64a29109d61713fd496e8897',
      '48001ec4e3f1581b303a30411e720d758e5584fbc1df3fdac0aaccaf1b057a88'),
     (V,'T1075_MOTION_CHECK','066390afafaf7778ce4aec3bdef77f0e658187ae1cd7f21fc70e0e434ccf68e6',
      'fb293ee47a1654a0a7cc095736b0a28a4c69821968104a52cd1e20c419781286')]
def verify():
    guard()
    receipts={}
    for folder,name,a,b in PIN:
        auth=D/(name+'_AUTHORIZATION.json')
        assert _sha(auth)==a and _sha(folder/'LOCAL_READBACK.json')==b
        reg=read(auth)
        assert _retired(reg['service_pid'],reg['service_ticks'])
        assert reg['actor_updates']==reg['physics']==reg['optimizer_steps']==0
        assert reg['cpus']==workers.topology()
        s.leases.verify_inputs(reg)
        q=_receipt(folder,auth,guard)
        assert q['bytes']<reg['bytes_max'] and not list(folder.rglob('FAIL*'))
        procs=list(folder.rglob('START.json'))
        for f in procs:
            r=read(f)
            assert _retired(r['pid'],r['ticks']) and read(f.parent/'END.json')['state']=='PASS'
        audit=read(folder/'audit/RESULT.json')
        assert audit['state']=='AUDIT_PASS'
        for key,ref in audit['ledger'].items():
            assert ledger(folder/key,read(folder/key/'SAMPLING.json'))==ref
            assert ref['workers']==16 and not ref['overlap_samples']
        receipts[name]=dict(**q,retired=len(procs),registered=len(reg['inputs']),
            samples=sum(x['samples'] for x in audit['ledger'].values()),overlap=0)
    a=read(H/'audit/RESULT.json');b=read(V/'audit/RESULT.json')
    assert a['frozen']['gpu']=={'enabled':False,'reason':'CalledProcessError'}
    assert not a['go_new_layout'] and not b['fit'] and b['future_labels'] and not b['training_authorized']
    assert b['cold_sha']==_sha(V/'countqr/RESULT.json')
    return a,b,receipts

def extract(a,b):
    z=read(H/'solve/RESULT.json')
    r=z['rows'];f=read(H/'prefix/RESULT.json')
    assert [o['i'] for o in f]==[o['i'] for o in r]==list(range(192))
    for i,m in enumerate(z['folds']):
        assert m['train']==[k for k in range(192) if k//64!=i]
        assert m['model']['support'][:12]==[len(m['train'])//2]*12
    names=(*KEYS,'old')
    dev=dict(features=[v['x'] for v in f],truth_x=[v['target'] for v in r],
      old=[v['old']['lon'] for v in r],x_check={k:[v[k]['lon'][:12] for v in r] for k in names},
      truth=[v['truth'] for v in r],lower={k:[v[k]['adjusted'] for v in r] for k in names})
    panels={}
    for tag,h,raw in [('T1071','t1071_cross','t1071_cross'),('T1073','t1073_cross','t1073_readonly')]:
        guard()
        v=read(H/'revisit/RESULT.json')[tag]['rows']
        w=read(V/'prefix/RESULT.json')[tag]
        c=read(D/(tag+'_FACTOR_AUTHORIZATION.json'))['cards']
        p=read(R/h/'FORECAST.json')['rows']
        original=read(R/raw/'read/RESULT.json')
        truth=b['panels'][tag]['I']['truth']
        geometry=[];policy=[];measured=[]
        for i in range(64):
            assert v[i]['i']==w[i]['i']==p[i]['i']==original[i]['i']==i
            row=c[f'L{i:02d}'];peer=c[f'L{i^4:02d}']
            j=i//4%2
            assert row['controller']==j and peer['controller']==1-j
            assert row['policy_sha']==('851888b5d0ea558f09f7575a4ce032de5c8906a3a9170e8e45e8725a0826dbd9',
                                     '379cfb85e47e5ecf3d074302b096f8dee7044bcdefe806f5ebead58791b600e1')[j]
            assert all(row[k]==peer[k] for k in row if k not in ('index','controller','policy_sha'))
            policy.append(j)
            y=original[i]['arms']
            assert [y[k]['clear'] for k in [3,2]]==truth[i]
            measured.append([min(*y[k]['gap'],y[k]['third']) for k in (3,2)])
            item=w[i]['I']
            assert item['buffer'][2:4]==[0.,0.]
            assert all(w[i][k]['adjusted'][1]==p[i]['adjusted'][1] for k in CASES)
            g=p[i]['alignment']
            geometry.append(dict(origin=g['origin'],people=g['people'],lateral_yaw=np.array(p[i]['motion']['pose'])[0,:,1:].tolist(),
                past=[x-y for x,y in zip(item['components'][:2],item['buffer'][:2],strict=True)],A=p[i]['adjusted'][1]))
        panels[tag]=dict(features=[z['x'] for z in v],target=[z['target'] for z in w],
            x_check={k:[z[k]['lon'] for z in v] for k in KEYS},truth=truth,measured=measured,
            lower={k:[z[k]['adjusted'] for z in w] for k in CASES},policy=policy,geometry=geometry)
    return dict(models=[v['model'] for v in z['folds']],development=dev,panels=panels)

def reconcile(a,b,d,out):
    for k,z in out['development'].items():
        m=a['metrics']['all']['table'][k]
        np.testing.assert_allclose([z['point'],z['change'],z['amplitude']],[m['absolute'],m['change'],m['amplitude']],rtol=0,atol=1e-9)
        assert z['kept']==m['kept'] and z['false']==m['false']
    for key,z in out['bounds'].items():
        m=b['summary'][key]
        np.testing.assert_allclose([z['linear'],z['quadratic'],z['change']],[-2*m['alignment'],m['explicit']**2,m['I']**2-m['B']**2],rtol=0,atol=1e-9)
    for tag,z in out['retrospective'].items():
        for k,r in z['arms'].items():
            ref=b['panels'][tag][k];tab=ref['tables']['calibrated']
            assert r['kept']==tab['kept'] and r['false']==tab['false'] and r['exact']==len(tab['exact'])
            assert r['swaps']==[x for x,y in ref['swap']] and r['caught']==[x for x,y in tab['swap']]
            assert len(r['fake'])==ref['events']['swap']['false']
            assert not ref['missing']
        assert z['arms']['I']['kept']==a['retrospective'][tag]['I']['tables']['calibrated']['kept']
    return [sum(z['matched'][j] for z in out['retrospective'].values()) for j in range(4)]

README="""S7    Separating displacement level and rear-speed response

Extract all files. Use Python 3.10 or later with NumPy and run
    python -B reproduce.py
Run with assertions enabled. Each file except the manifest has a SHA-256 entry.
All inputs are derived simulator quantities in SI units. Results use mm and mm^2.
The script checks the frozen linear forecasts, threshold counts, response error
identity, controller matching and all seven retrospective clearance calculations.
It does not rerun the simulator, train a policy, refit models, align lidar returns
or estimate margins. The archive contains no navigation policy or author details.

Development consists of 3 blocks of 64 starts. Each block is predicted by a model
fitted on the other two blocks. The fourth readout uses all development starts.
The feature matrix contains the scaled rear speed followed by 28 baseline
coordinates. The scaled speed is (estimated speed magnitude - 0.245)/0.03.
B predicts anchored longitudinal displacement. S adds a constant slope, I adds
the vehicle-conditioned slope. J fits the same joint basis directly. The previous
model (old) is supplied as saved predictions. Development clearance bounds
and labels are supplied for recounting. Models predict one prefix at a time.
The 12 primary knots run from 3.8 to 6.0 s at 0.2 s intervals. Arrays x_check
serve only as numerical checks. truth_x and target are measured displacements.

T1071 and T1073 are BOTH previously examined panels for this study. Each has
four geometries and 64 starts. Start IDs begin at zero. Slow starts i satisfy
i mod 4 < 2. The fast counterpart is i+2. Toggling bit 2 (i XOR 4) switches
controllers without changing the geometry, reflection or pedestrian paths.
The matched counts are neither improved, only controller 0, only controller 1,
both improved. A win requires smaller 12-knot response MSE with I than with B.
net_mse_mm2 gives I minus B in ascending slow-start order. All groups repeat
geometries. They are not independent trials.

Columns for safety are U (restore drive at 3.6 s) and A (reduce until 6 s).
The qualification label requires arrival and at least 50 mm throughout.
Permission uses the adjusted lower value > 0.05 + 1e-12 m. An exact swap
requires correct sets at both ends of a true exchange of the only qualifying
action. Lists of swaps, caught and fake give the slow index. Geometry includes
frozen alignment, lateral and heading forecasts, adjusted historical values
and the invariant A score. U has zero estimated future margins. Predictions
use 32 knots and linearly interpolated poses every 20 ms. All values called
'lower' are model scores, without a statistical coverage guarantee.

I is the only primary prediction. The other six variants require actual future
motion and cannot be used online. Mean and difference replace the pair mean
or fast-minus-slow contrast. Both replaces the entire longitudinal series.
Early, late and tail use recorded increments during 3.6-4.8 s, 4.8-6.0 s
and 6.0-10.0 s respectively. All other increments stay fixed. These are
sensitivity checks only. No new-layout validation or closed-loop gain is claimed.
"""
def pack(d,out):
    dumps=lambda u:json.dumps(u,allow_nan=False,separators=(',',':')).encode()
    files={'motion.json':dumps(d),'expected.json':dumps(out),'README.txt':README.encode(),
           'reproduce.py':(E/'t1075_reproduce.py').read_bytes()}
    assert all(x not in data for data in files.values() for x in (b'/home/',b'http://',b'https://',b'@gmail',b'@gznu',b'policy_sha'))
    files['SHA256SUMS.txt']=''.join(hashlib.sha256(b).hexdigest()+'  '+k+'\n' for k,b in sorted(files.items())).encode()
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w') as z:
        for k,b in sorted(files.items()):
            z.writestr(zipfile.ZipInfo(k,date_time=(2026,12,17,0,0,0)),b,compress_type=zipfile.ZIP_DEFLATED)
    assert sum(map(len,files.values()))+len(buf.getvalue())<10*2**20
    with tempfile.TemporaryDirectory(dir=P) as tmp:
        with zipfile.ZipFile(io.BytesIO(buf.getvalue())) as z:
            assert z.testzip() is None and set(z.namelist())==files.keys()
            z.extractall(tmp)
        guard()
        pr=subprocess.run([sys.executable,'-B','reproduce.py'],cwd=tmp,timeout=120,capture_output=True)
        assert pr.returncode==0,pr.stderr.decode()
        assert pr.stdout.splitlines()[-1].startswith(b'PASS | 192')
        assert all((Path(tmp)/k).read_bytes()==b for k,b in files.items())
    return buf.getvalue(),pr.stdout

def figure(d,out):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
        'axes.spines.left':False,'axes.spines.bottom':False,'text.color':'#18364a','axes.labelcolor':'#18364a',
        'xtick.color':'#354e60','ytick.color':'#354e60','xtick.major.size':0,'ytick.major.size':0})
    f,(a,b)=plt.subplots(1,2,figsize=(12.4,5.05),gridspec_kw={'width_ratios':[1,1.22]})
    f.subplots_adjust(top=.75,bottom=.24,left=.145,right=.976,wspace=.31)
    f.text(.026,.924,'Rear-speed response and safety decisions',fontsize=18,weight='bold')
    f.text(.026,.862,'U restores normal drive at 3.6 s. A remains frozen. Smaller response error is better.',fontsize=11)
    for ax in (a,b):
        ax.set_axisbelow(True)
    a.set_title('A   Development  /  96 pairs',loc='left',fontsize=12,pad=14,weight='bold')
    b.set_title('B   Retrospective  /  T1071',loc='left',fontsize=12,pad=14,weight='bold')
    m=out['development']
    names=['Zero change','Original','B   Level','S   Mean slope','I   Interaction','J   Joint fit']
    val=[repro.rms(repro.delta(np.asarray(d['development']['truth_x'])*1000))]+[m[k]['change'] for k in ['old','B','S','I','J']]
    xx=np.arange(6)
    a.barh(xx,val,color=['#9aadb9','#426583','#127e76','#426583','#bf5129','#426583'],height=.59)
    a.set_yticks(xx,names);a.invert_yaxis();a.set_xlim(0,1.71)
    a.set_xticks([0,.5,1.,1.5]);a.grid(axis='x',color='#dfe8eb')
    a.set_xlabel('Fast–slow displacement RMSE (mm)',labelpad=10)
    for j,y in enumerate(val):a.text(y+.035,j,f'{y:.3f}',va='center',fontsize=10)
    panel=d['panels']['T1071']
    labels=['Measured','I forecast','True mean','True difference','Both true']
    colors=['#355d88','#bf5129','#148577']
    b.axhline(50,ls=(0,(4,3)),color='#283d49',lw=1.1)
    b.axvspan(1.55,4.48,color='#f1f4f6',zorder=-2)
    for j,i in enumerate([11,36,38]):
        vals=[panel['measured'][i][0]*1000]+[panel['lower'][k][i][0]*1000 for k in ('I','mean','difference','both')]
        b.scatter(np.arange(5)+(j-1)*.16,vals,s=56,marker=['o','s','^'][j],color=colors[j],label=f'L{i}',zorder=5)
    b.set_ylabel('U clearance or adjusted score (mm)',labelpad=8)
    b.set_xticks(np.arange(5),['Measured','I forecast','True\nmean','True\ndifference','Both\ntrue'])
    b.set_xlim(-.47,4.48);b.set_ylim(47.3,52.65);b.set_yticks([48,49,50,51,52]);b.grid(axis='y',color='#dae5eb')
    b.legend(ncol=3,loc='upper left',frameon=False,columnspacing=1.3,handletextpad=.25)
    f.text(.026,.062,'Dashed line = 50 mm threshold. Shaded columns use recorded future motion for diagnosis only.',fontsize=10.5)
    buf=io.BytesIO();f.savefig(buf,format='png',dpi=160,facecolor='white');plt.close(f)
    return buf.getvalue()

def save(path,data):
    if path.exists():assert path.read_bytes()==data
    else:
        with path.open('xb') as f:f.write(data)
    assert path.read_bytes()==data

def main():
    start=time.monotonic()
    a,b,r=verify()
    d=extract(a,b)
    out=repro.summary(d)
    matched=reconcile(a,b,d,out)
    print('Reconciled',r,matched,out['bounds'],flush=True)
    if sys.argv[1]=='check':return
    assert sys.argv[1]=='publish' and not (P/'LOCAL_READBACK.json').exists()
    P.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=P) as tmp:
        os.environ['MPLCONFIGDIR']=tmp
        fig=figure(d,out)
    guard()
    data,log=pack(d,out)
    assert time.monotonic()-start<900
    for f,bts in [(ZIP,data),(FIG,fig),(P/'S7_READBACK.txt',log)]:save(f,bts)
    result=dict(state='RECONCILED',originals=r,verified=out,matched=matched,actor_updates=0,physics=0,
        fit=0,new_panel=False,gates=a['gates'],gpu=a['frozen']['gpu'],zip_sha256=_sha(ZIP),fig_sha256=_sha(FIG))
    save(P/'NUMERICAL_CHECK.json',(json.dumps(result,allow_nan=False,indent=2)+'\n').encode())
    print(len(data),_sha(ZIP),log.splitlines()[-1])
if __name__=='__main__':
    assert __debug__
    with (R/'.stage_writer.lock').open('rb') as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
