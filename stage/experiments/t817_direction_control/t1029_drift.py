"""Post hoc side-stratified checks from completed files only. No simulation or policy evaluation."""
import fcntl,io,math,hashlib
import numpy as np
from t1029_audit import R,OUT,H,guard,s,read,write,ROOT,ARMS,_sha,_unpack,REG
DEST=OUT/'SIDE_AND_MARGIN.json'
def calculate():
    a=s.end('check');rows=s.end('read');spec=read(REG)
    inputs=[H/'LOCAL_READBACK.json',H/'score/RESULT.json',OUT/'check/RESULT.json',OUT/'read/RESULT.json',REG]
    source={(v['key'],v['arm']):ROOT/v['source'] for v in read(inputs[1])['rows']}
    assert _sha(inputs[1])==read(H/'audit/RESULT.json')['score_sha']
    measurements=[];threshold=[];q=[]
    for r in rows:
        guard()
        index=r['id'];c=spec['cards'][r['key']]
        side=1 if c['org'][0][1]>c['pose'][1] else -1
        assert side==r['side']
        vals=[]
        for j,arm in enumerate(ARMS):
            p=source[r['key'],arm];d=read(p/'DONE.json');w=r['arms'][j]
            assert d['arm']==arm and d['key']==r['key'] and d['steps']==w['steps']
            assert _sha(p/'control.npy')==d['hashes']['control.npy']
            ctrl=np.load(p/'control.npy',allow_pickle=False)
            g=np.load(io.BytesIO(_unpack(p,d,'geometry.npy',240)),allow_pickle=False)
            assert len(g)>1400
            pos=g[[500,600,1400],:2]-g[400,:2]
            np.testing.assert_array_equal(pos,w['xy'][:3])
            # From 1.0 s to 2.8 s, excluding the steering intervention itself.
            wheel=(g[1400,11:13]-g[500,11:13]).mean()/1.8
            cmd=ctrl[1:10,2:4].mean()
            assert abs(wheel-np.diff(g[500:1401,11:13],axis=0).sum()/3.6)<1.e-10
            assert abs(cmd-math.fsum(ctrl[1:10,2:4].ravel())/18)<1.e-10
            each=[1000*pos[0,0],1000*pos[1,0],1000*pos[2,0],1000*pos[2,1],cmd,wheel]
            vals.append(each)
            if j==5:
                assert d['outcome']=='arrival' and not d['contacts']
                lo=g[:,20:23].min(0);hi=g[:,26:29].min(0)
                assert (min(lo)>=.05)==w['clear']
                if min(lo)<.05<=min(hi):q.append(index)
                if r['arms'][0]['contact']==1:
                    first=int(np.flatnonzero(g[:,21]<.05)[0])
                    assert first==w['first_below'][1] and first<=1800
                    threshold.append(dict(id=index,first_lower_s=first*.002,pre_min_mm=1000*min(g[:1801,21]),
                        pre_upper_mm=1000*min(g[:1801,27]),min_mm=1000*lo[1],upper_mm=1000*hi[1],front_mm=1000*lo[0]))
        measurements.append(dict(id=index,side=side,v=vals))
    x=np.array([v['v'] for v in measurements])
    side_stats={}
    for sign in [-1,1]:
        mask=np.array([v['side']==sign for v in measurements])
        assert sum(mask)==32
        pairs={}
        for i,j in [(1,2),(1,3),(5,6),(5,7)]:
            diff=x[mask,j]-x[mask,i]
            pairs[f'{i}_{j}']=dict(quantiles=np.quantile(diff,[.1,.5,.9],axis=0).tolist(),
                more_x=int((diff[:,2]>0).sum()),more_actual=int((diff[:,5]>0).sum()))
        group=[r for r in rows if r['side']==sign]
        counts=[dict(clear=sum(r['arms'][j]['clear'] for r in group),front=sum(r['arms'][j]['contact']==0 for r in group),
             rear=sum(r['arms'][j]['contact']==1 for r in group)) for j in range(8)]
        side_stats[str(sign)]=dict(n=len(group),counts=counts,pairs=pairs)
    assert [v['id'] for v in threshold]==a['cases']['rear']
    for key in ['clear','front','rear']:
        assert [sum(v['counts'][j][key] for v in side_stats.values()) for j in range(8)]==a['tables']['all']['safe' if key=='clear' else key]
    return dict(stage='descriptive_post_hoc',inputs={str(f.relative_to(ROOT)):_sha(f) for f in inputs},steps_added=0,fit=0,
        columns=['x1_mm','x1p2_mm','x2p8_mm','y2p8_mm','mean_command_rad_s','mean_measured_rad_s'],arms=ARMS,
        threshold=threshold,ambiguous_return=q,side_stats=side_stats,rows=measurements)
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);guard()
        assert not DEST.exists()
        v=calculate();write(DEST,v)
        assert read(DEST)==v
        print(len(v['rows']),v['ambiguous_return'],v['side_stats']['1']['pairs']['1_2']['quantiles'][1])
