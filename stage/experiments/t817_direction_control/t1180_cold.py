from t1178_control import *
import numpy as np,math
A=R/'t1178_ego'
B=R/'t1179_ego_score'
D0=R/'t1175_progress'
Y=R/'t1177_rear_projection'
def sign(v):return int(v>1.e-10)-int(v< -1.e-10)
def run():
    out=start('INDEPENDENT')
    assert not (out/'MAIN_START.json').exists()
    r=load(B/'INDEPENDENT.json')['findings'];prior=load(D0/'INDEPENDENT.json')['findings']['pairs']
    old=load(Y/'INDEPENDENT.json')['findings']['rows']
    people=load(R/'t1176_goal_frame/COLD_FORECAST.json')
    packet=load(A/'COLD6.json')['findings']
    five,six=[np.load(A/('COLD'+str(k)+'.npy'),allow_pickle=False,mmap_mode='r') for k in (5,6)]
    arms={}
    for i,n in enumerate(sorted(r['rows'])):
        assert packet[n]['people']==people[n][1]
        stop,label,w=r['rows'][n];count=stop-600
        assert old[n][:2]==[count,label]
        drift=max(abs(float(a)-float(b)) for a,b in zip(five[i,100],six[i,0]))
        y,z=old[n][3][2],old[n][4][2];p=w['6']['last'][1]
        def features(a):
            return a[:2]+[max(a[2],a[4]),max(a[3],a[5],a[6],a[7])]
        motion={}
        for k in ['5','6']:
            g=w[k];points=g['nodes'];assert g['du'][0]==[0.,0.]
            num=stop-100*int(k)
            motion[k]=[num,features(points['100']) if num>=100 else [],features(points['pre']),
                       max((max(u) for u in g['du'][1:]),default=0.)]
        arms[n]=[drift,motion,[p,y,z,p-y,y-z],label,w['6']['first'][1]]
    health()
    pairs={};inter={}
    for key,(names,v,_,piece,_) in r['pairs'].items():
        if not key.endswith(('01','23')):continue
        assert prior[key][0]==names
        h,_,c,_=prior[key][-1]
        assert abs(h+c-v[3])<1.e-9
        a,b=piece
        x,y=a-h,b-c;z=math.fsum([v[7],-v[0],-x,-y])
        assert abs(x+y-v[6]+v[3])<1e-9 and abs(z+x+y+v[0]-v[7])<1e-9
        pairs[key]=[v[0],v[7],h,a,c,b,x,y,z]
    for key in pairs:
        if not key.endswith('01'):continue
        block=key[:-3];x=pairs[key];y=pairs[block+':23']
        inter[block]=[b-a for a,b in zip(x,y)]
    assert len(arms)==572 and len(pairs)==286 and len(inter)==143
    finish(out,'INDEPENDENT','SCALAR',read_main=False,physics=0,policy_queries=0,
        findings=dict(arms=arms,pairs=pairs,inter=inter))
if __name__=='__main__':run()
