"""Post-hoc readout only. Complex local frame, scalar rows, independent index order."""
from t1178_control import *
import math,cmath,numpy as np

def sign(x):
    return (x>1e-10)-(x< -1e-10)

def breakdown(data,ids):
    picks=[data[k] for k in ids]
    n=len(picks)
    sums=[math.fsum(v[j]**2 for v in picks) for j in (6,3,4)]
    sums.append(math.fsum(2*v[3]*v[4] for v in picks))
    assert abs(sums[0]-sum(sums[1:]))<=1e-9
    counts=[0]*4
    for v in picks:
        counts[max(range(4),key=lambda j:abs(v[2+j]))]+=1
    return [n,sums,[math.sqrt(x/n) for x in sums[:3]] if n else [],counts]

def run():
    out=start('INDEPENDENT')
    assert not (out/'MAIN_START.json').exists()
    truth=load(R/'t1175_progress/INDEPENDENT.json')['findings']['pairs']
    forecast=load(R/'t1176_goal_frame/COLD_FORECAST.json')
    geom=load(R/'t1177_rear_projection/INDEPENDENT.json')['findings']['rows']
    result={};errors={};timed={}
    for tag,directory,src in [('old','t1178_ego','t1179_ego_score'),('new','t1181_visible_state','t1182_visible_score')]:
        health()
        f=load(R/src/'INDEPENDENT.json')['findings']
        prefix=R/directory
        obs=load(prefix/'COLD5.json')['findings']
        people=load(prefix/'COLD6.json')['findings']
        q=np.load(prefix/'COLD5.npy',allow_pickle=False,mmap_mode='r')
        assert q.shape==(572,401,13) and sorted(f['rows'])==sorted(obs)==sorted(geom)
        arms={};pairs={};diff={};shift=set();bad=set()
        for i,n in enumerate(sorted(obs)):
            if i%96==0:health()
            end,event,w=f['rows'][n];T=end-500
            L,_,terms,H=f['plans'][n]
            assert 100<min(T,L)<=max(T,L)<=400
            assert geom[n][:2]==[T-100,event] and people[n]['people']==forecast[n][1]
            line=q[i]
            home=complex(*line[0,:2]);goal=complex(*obs[n]['goal'])
            a,b,c,d=map(float,line[0,3:7])
            rot=cmath.exp(-1j*math.atan2(2*(a*d+b*c),1-2*(c*c+d*d)))
            points=[complex(*v) for v in line[:,:2]]
            assert max(abs(x-y) for x,y in zip(points,points[1:]))<.02
            d0=[abs(goal-(v-home)*rot) for v in points]
            def gain(l,r):return math.fsum(80*(d0[i-1]-d0[i]) for i in range(l+1,r+1))
            h=gain(0,100);l=gain(100,L);t=gain(100,T)
            assert max(abs(h-H),abs(l-(terms[0]-H)))<1e-9
            p=w['6']['last'][1];y=geom[n][3][2];z=geom[n][4][2]
            arms[n]=[T,L,l,t,h,p,y,z,p-y,y-z,event,w['6']['first'][1]]
        for k,(names,v,_,piece,_) in f['pairs'].items():
            if not k.endswith(('01','23')):continue
            assert truth[k][0]==names
            h,_,c,_=truth[k][-1]
            x,y=map(arms.get,names)
            if x[0]!=x[1] or y[0]!=y[1]:shift.add(k)
            if sign(v[0])!=sign(v[7]):bad.add(k)
            assert sign(v[0])!=0
            H=y[4]-x[4]-h
            K=y[3]-x[3]-c
            D=(y[2]-y[3])-(x[2]-x[3])
            O=(v[7]-v[6])-(v[0]-v[3]);C=piece[1]-c
            assert max(abs(piece[0]-(H+h)),abs(K+D-C),abs(v[7]-v[0]-math.fsum([H,K,D,O])))<1e-9
            pairs[k]=[v[0],v[7],H,K,D,O,C]
        true=[];miss=[];false=[]
        for k in pairs:
            if k.endswith('23'):continue
            assert k.endswith('01')
            g=k[:-3];j=g+':23';x,y=pairs[k],pairs[j]
            diff[g]=[b-a for a,b in zip(x,y)]
            if sign(x[0])!=sign(y[0]):
                true.append(g)
                if k in bad or j in bad:miss.append(g)
            elif sign(x[1])*sign(y[1])<0:false.append(g)
        assert (len(arms),len(pairs),len(diff),len(true))==(572,286,143,23)
        timed[tag]=shift;errors[tag]=bad
        result[tag]=dict(arms=arms,pairs=pairs,inter=diff,
            wrong=sorted(bad),shift=sorted(shift),miss=sorted(miss),false=sorted(false),true=sorted(true))
    for tag,t in result.items():
        pairs=t['pairs'];inter=t['inter']
        same=set(pairs)-timed['old']-timed['new']
        subsets={'all':set(pairs),'wrong':errors[tag],'timing':timed[tag],'exact':set(pairs)-timed[tag],
                 'both_exact':same,'either_off':set(pairs)-same,'lost':errors['new']-errors['old']}
        t['sets']={k:breakdown(pairs,ids) for k,ids in subsets.items()}
        t['blocks']={k:breakdown(inter,t[k]) for k in ('true','miss','false')}
    finish(out,'INDEPENDENT','SCALAR',read_main=False,physics=0,policy_queries=0,findings=result)
if __name__=='__main__':run()
