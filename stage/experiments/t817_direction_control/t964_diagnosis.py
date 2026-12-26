"""Descriptive extraction check after T964. F-side only. No fit or simulation."""
import os,math,time,fcntl
import numpy as np
from t964_folds import PRE,OUT,AUTH,Path,fixed,base,t,read,write,cal,available,leases,smt
HERE=Path(__file__).resolve()
DIAG=fixed.RUNS/'t964_diagnosis'
def summarize(rows):
    out=dict(roots=len(rows),arms=4*len(rows))
    for mode in ('base','motion'):
        out[mode]={k:sum(r[mode][k] for r in rows) for k in ('miss','miss_hit','under','hit','false_alarm')}
        out[mode]['rear_mae_cm']=sum(v[mode]['rear_mae_cm'] for v in rows)/len(rows)
    if rows[0]['valid']:
        for k in ('pos_cm','vel_cm_s','end_cm','rms_mm'):
            out[k]=np.quantile([r[k] for r in rows],[0,.5,.9,1]).tolist()
        out['wrong_lateral_sign']=sum(r['wrong_lateral_sign'] for r in rows)
    return out
def main():
    cal.resource();smt.topology();until=time.monotonic()+120
    assert not DIAG.exists()
    for p in [OUT/'LOCAL_READBACK.json']:t.check_receipt(p)
    inputs=[OUT/'LOCAL_READBACK.json',OUT/'audit/RESULT.json',PRE/'train/RESULT.json',PRE/'fit/RESULT.json',HERE,AUTH,OUT/'fit/EXTRACTION.json']
    manifest=read(PRE/'train/RESULT.json')
    pins={base.pin(f):fixed.sha(f) for f in inputs}
    for i in range(64):
        ep=PRE/'train'/f'slot{i%16}'/str(i//16)
        for name in ('physics.f64','trace.npz'):pins[base.pin(ep/name)]=manifest[i]['hashes'][name]
    DIAG.mkdir()
    write(DIAG/'INPUTS.json',dict(inputs=pins,posthoc=True,max_seconds=120,source='F training records only, no new fit, no simulation',
        scope='accepted/fallback, in-sample geometric residual vs center, velocity, end-of-window extrapolation; decisions never receive truth'))
    leases.verify_inputs(read(DIAG/'INPUTS.json'))
    refs=read(PRE/'fit/RESULT.json')['train']['rows'];fits=read(OUT/'fit/EXTRACTION.json')
    rows={}
    for i,(key,r) in enumerate(sorted(refs.items())):
        available(14,until)
        fit=fits[key];rec=dict(valid=fit['fit'],n=fit['points'],packets=fit['packets'])
        ep=PRE/'train'/f'slot{i%16}'/str(i//16)
        p=np.fromfile(ep/'physics.f64','<f8').reshape(-1,17)
        with np.load(ep/'trace.npz',allow_pickle=False) as z:
            h=z['states'][:7];ids=z['ids'][:7]
            assert np.array_equal(z['poses'][6],p[599,:3])
        if fit['fit']:
            b=np.array(fit['estimate'])
            c,s=math.cos(p[599,2]),math.sin(p[599,2]);rot=np.array([[c,-s],[s,c]])
            pos=(p[599,9:11]-p[599,:2])@rot
            vel=(p[599,9:11]-p[99,9:11])@rot
            rec.update(pos_cm=float(np.linalg.norm(pos-b[:2])*100),vel_cm_s=float(np.linalg.norm(vel-b[2:4])*100),
                end_cm=float(np.linalg.norm(pos-b[:2]+1.6*(vel-b[2:4]))*100),wrong_lateral_sign=bool(vel[1]*b[3]<=0.))
            residuals=[]
            for k,x in enumerate(h.astype(float)):
                angle=math.atan2(h[-1,49],h[-1,50])-math.atan2(x[49],x[50])
                for j,d in enumerate(x[:48]*6):
                    ray=float(np.float32(-.75*math.pi+1.5*math.pi*j/47))
                    if d>=1.9 or math.cos(ray)>=-.28 or (.48+math.cos(ray)*d)>=-.08:continue
                    assert ids[k,j]==1
                    local=complex(.48+d*math.cos(ray)-10*x[51],d*math.sin(ray)-10*x[52])*complex(math.cos(angle),math.sin(angle))+10*complex(float(h[-1,51]),float(h[-1,52]))
                    center=complex(*b[:2])+.2*(k-6)*complex(*b[2:4])
                    residuals.append((abs(local-center)-b[4])**2)
            assert len(residuals)==fit['points']
            rec['rms_mm']=1000*math.sqrt(math.fsum(residuals)/len(residuals))
        for j,name in enumerate(['base','motion']):
            data=read(OUT/'fit'/f'result{i//8+8*j}.json')
            assert data['keys'][i%8]==key
            vals=data['pred']['conditioned'][i%8];arms=list(r['arms'].values())
            miss=hit=under=mh=fa=0;error=0
            for u,z in enumerate(arms):
                pred=vals[u if r['x'][0]>0 else u^1]
                y=z['gap']
                error+=abs(y[1]-pred[1])*25
                miss+=int(y[2]<.05<=pred[2]);mh+=int(bool(z['contacts']) and pred[2]>=.05)
                hit+=int(bool(z['contacts']));under+=int(y[2]<.05);fa+=int(pred[2]<.05<=y[2])
            rec[name]=dict(miss=miss,miss_hit=mh,hit=hit,under=under,false_alarm=fa,rear_mae_cm=error)
        rows[key]=rec
    groups={'accepted':summarize([r for r in rows.values() if r['valid']]),'fallback':summarize([r for r in rows.values() if not r['valid']])}
    a=read(OUT/'audit/RESULT.json');assert a['state']=='AUDIT_PASS'
    for k,name in [('base','summary'),('motion','motion')]:
        agg=a['summary']['metrics'][name]['conditioned']
        assert sum(v[k]['miss'] for v in groups.values())==agg['missed']
        assert sum(v[k]['miss_hit'] for v in groups.values())==agg['missed_contacts']
        assert abs(sum(v[k]['rear_mae_cm']*v['roots'] for v in groups.values())/64-agg['mae_cm'][1])<1.e-10
    leases.verify_inputs(read(DIAG/'INPUTS.json'))
    write(DIAG/'RESULT.json',dict(posthoc=True,groups=groups,rows=rows,physics=0,updates=0,quantiles=[0,.5,.9,1]))
    t.receipt([HERE,DIAG/'INPUTS.json',DIAG/'RESULT.json'],DIAG/'LOCAL_READBACK.json')
    print(groups)
if __name__=='__main__':
    with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);main()
