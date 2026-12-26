"""CPU audit first. Complex rotations, variable-length vectors and signed sums."""
from t1190_inputs import *
from t1189_independent import path,check_and_measure
import gzip,math

def sign(x):
    return 1 if x>1e-10 else -1 if x< -1e-10 else 0

def run():
    out=start('INDEPENDENT')
    assert not (out/'MAIN_START.json').exists()
    ns,files,pred,commands,members,prev,geo,score=inputs(out,'INDEPENDENT')
    data={};du={};ends={};lines=decoded=0;worst=np.zeros(5);mx=0.
    for i,n in enumerate(ns):
        if i%64==0:health()
        rows=[]
        with gzip.open(files[n]) as f:
            for step,line in enumerate(f,1):
                if step<700:continue
                row=json.loads(line)
                assert step==row['step']<=900
                rows.append(row)
        lines+=step;decoded+=len(rows)
        a=geo[n];x=score[n][2]['6']
        assert score[n][:2]==[step,a['event']] and step==600+a['steps']
        if rows:
            assert rows[-1]['contact']=={'none':[],'front':['real_circle_obs_0'],'rear':['real_circle_obs_1']}[a['event']]
            assert all(r['status']=='running' and not r['contact'] for r in rows[:-1])
            assert rows[-1]['status']!='running'
        m=max(step-700,0)
        err=[]
        for j in range(2):
            segment=rows[1+j*100:101+j*100]
            if not segment:continue
            u=segment[0]['entered']
            assert all(r['entered']==u for r in segment)
            d=[float(v-b) for v,b in zip(u,commands[n][j],strict=True)]
            assert len(d)==2 and max(abs(abs(v)-s) for v,s in zip(d,x['du'][1+j]))<=1e-9
            err.append(d)
        assert len(x['du'])==len(err)+1
        du[n]=err
        first=[z[0] for z in a['near'][2]]
        assert x['first']==first==[h if h<=step-600 else 0 for h in x['entire']]
        def last(branch):
            k=a['near'][branch][1][1]
            return float((k[1] or k[0])[-1])
        assert abs(last(2)-x['last'][1])<=1e-9
        t=min([h for h in x['entire'] if h] or [300])
        start_yaw=float(prev[n][3][7])
        assert prev[n][0]==min(100,step-600)
        switch=None
        v=np.empty((0,40))
        if m:
            real=path(np.array([row['qpos'][:13] for row in rows]))
            est=path(pred[i,:m+1])
            v,checks=check_and_measure(real,est)
            worst=np.maximum(worst,checks)
            c=np.cumsum(v[:,6])+start_yaw
            switch=next((701+k for k,y in enumerate(c) if sign(start_yaw)*sign(y)<0),None)
            prior=a['motion'][1][1]
            mx=max(mx,abs(math.fsum(v[:,6])+prior[10]),abs(c[-1]+prior[13]))
        else:assert not a['motion'][1][1]
        assert len(v)==m and mx<=1e-9
        data[n]=v
        ends[n]=[step,a['event'],rows[-1]['status'] if rows else None,900-step,
                 [z[0] for z in a['near'][0]],first,x['entire'],600+t-step,last(0),last(2),
                 start_yaw if step>=700 else None,switch]
    assert (lines,decoded,sum(map(len,data.values())))==(482808,83602,83083)
    records={}
    for kind,unit in members.items():
        result={}
        for key,names in unit.items():
            c={1:[1],2:[-1,1],4:[1,-1,-1,1]}[len(names)]
            m=min(len(data[n]) for n in names)
            v=sum(z*data[n][:m] for z,n in zip(c,names))
            def part(l,r):
                r=min(r,m)
                if r<=l:return []
                sums=np.sum(v[l:r],axis=0)
                sums[7]=math.fsum(v[:r,6])
                return sums.tolist()
            blocks=[part(j,j+50) for j in (0,50,100,150)]+[part(0,m)]
            actions=[[math.fsum(z*du[n][j][k] for z,n in zip(c,names)) for k in (0,1)]
                     for j in range(2) if m>j*100]
            result[key]=[m,blocks,actions]
        records[kind]=result
    finish(out,'INDEPENDENT','COMPLEX_PREFIX_AUDIT',read_main=False,
        findings=dict(log_rows=lines,decoded=decoded,records=records,ends=ends,
                      identity_max=worst.tolist(),endpoint_max=float(mx)))
if __name__=='__main__':run()
