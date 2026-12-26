"""Paired TRAIN diagnostics, cold route. No state labels before value snapshot."""
from t1182_cold import *
P=R/'t1184_wheel_constraint'

def rim(q,vel,omega):
    # Ground tangent velocity of the material point at the bottom of the nominal central rim.
    a=np.array(q[4:7]);real=q[3]
    def world(x):
        z=np.array(x)
        return z+2*np.cross(a,real*z+np.cross(a,z))
    up=np.array([0.,0.,1.]);ax=world(up);base=world(vel[3:6]);velocity=np.array(vel[:3])
    flat=complex(*vel[:2])*cmath.rect(1.,-ang(q))
    plane=[];rim3=[]
    for i,(x,y) in enumerate(((.3,.27),(.3,-.27),(-.3,.27),(-.3,-.27))):
        delta=q[7+2*i] if i<2 else 0.
        steer=vel[6+2*i] if i<2 else 0.
        u=((flat+1j*vel[5]*complex(x,y))*cmath.rect(1.,-delta)).real
        plane.append(float(.12*omega[i]-u))
        n=world([-math.sin(delta),math.cos(delta),0.])
        t=np.cross(n,up);t/=np.linalg.norm(t)
        p=-(up-n*(up@n));p*=.12/np.linalg.norm(p)
        hub=velocity+np.cross(base,world([x,y,-.12]))
        w=base+ax*steer+n*omega[i]
        rim3.append(float(-t@(hub+np.cross(w,p))))
    return [list(map(float,omega)),plane,rim3]

def label_wheels(path,tail,idx,bank,pred,n,newq):
    rows={}
    with (path.parent/'decisions.jsonl').open('rb') as f:
        for i in range(5):next(f)
        for k in (5,6):
            item=json.loads(next(f));obs=item['frame'];q=obs['qpos'];v=obs['qvel']
            assert item['k']==k and obs['step']==k*100 and q==tail[100*(k-5)]['qpos']
            assert v[10:12]==obs['rear_qvel'] and item['observation_hash']==pred[k][n]['input'][0]
            w=pred[k][n]['wheel'];omega=[v[j] for j in (7,9,10,11)]
            rows[str(k)]=[item['observation_hash'],rim(q,v,omega)]
            for rate in [w['before'],w['after'],[u/.12 for u in w['u_after']]]:
                rows[str(k)].append(rim(w['q'],w['v'],rate))
            assert max(abs(i-j) for i,j in zip(rows[str(k)][3][1],w['slip_after']))<1e-9
    def speed(x,y):
        return [float((x[j]-y[j])/.002) for j in (8,10,11,12)]
    target=speed(tail[100]['qpos'],tail[99]['qpos'])
    assert max(abs(v-w) for v,w in zip(target,rows['6'][1][0]))<=1.e-9
    rows['next']=[rows['6'][1][0],speed(bank[idx,100],bank[idx,99]),speed(newq[100],newq[99])]
    return rows

def run():
    out=start('INDEPENDENT')
    assert not (out/'MAIN_START.json').exists()
    model=load(R/'t1128_factory/ASSEMBLY_CONTRACT.json')
    fixture=np.zeros((2,13));fixture[:,3]=1;fixture[1,7]=.25
    test=geometry(fixture,np.array([[.30,.80],[.30,.80]]),.22,model)
    assert test.shape==(2,5) and test[0,3]<test[0,0] and test[1,3]!=test[0,3]
    paths={p.parent.name:p for p in (C/'physical').glob('slot*/*/ticks.jsonl.gz')}
    keys=sorted(paths);assert len(keys)==572
    assert all(int(hashlib.sha256(('T1091-R1-layout-split-v1|'+n.split('-V')[0]).encode()).hexdigest(),16)%100<60 for n in keys)
    pred={};q={};gaps={};plans={}
    for k in [5,6]:
        packet=load(P/f'COLD{k}.json');verify(packet['arrays'])
        pred[k]=packet['findings']
        assert sorted(pred[k])==keys
        q[k]=dict(zip(keys,np.load(P/f'COLD{k}.npy',allow_pickle=False),strict=True))
        gaps[k]={}
        for pos in range(0,len(keys),24):
            health()
            group=keys[pos:pos+24]
            table=np.concatenate([q[k][n][:-1] for n in group])
            people=[[centers(pred[k][n],q[k][n],i) for n in group] for i in range(2)]
            both=[geometry(table,np.vstack(v),.22,model).min(1) for v in people]
            for index,n in enumerate(group):
                size=len(q[k][n])-1;arr=np.stack([v[index*size:(index+1)*size] for v in both],1)
                gaps[k][n]=arr
                if k==5:plans[n]=returns(q[k][n],pred[k][n],arr,[v[index] for v in people])
    snap=out/'COLD_VALUE.json'
    put(snap,plans);pin=sha(snap)
    old=load(F/'INDEPENDENT.json')['findings']['arms']
    rows={};total=0;wheels={}
    bank=np.load(R/'t1181_visible_state/COLD5.npy',allow_pickle=False,mmap_mode='r')
    for idx,n in enumerate(keys):
        if idx%20==0:health()
        with gzip.open(paths[n]) as fp:
            tail=[]
            for count,line in enumerate(fp,1):
                if count<500:continue
                z=json.loads(line);assert z['step']==count
                tail.append(z)
        wheels[n]=label_wheels(paths[n],tail,idx,bank,pred,n,q[5][n])
        total+=count
        assert [z['contact'],count]==old[n][2:4] and abs(math.fsum(x['reward'] for x in tail[1:])-old[n][5])<1e-9
        tag={'real_circle_obs_0':'front','real_circle_obs_1':'rear'}[z['contact'][0]] if z['contact'] else 'none'
        w={}
        for k in (5,6):
            logs=tail[100*(k-5):];num=len(logs)-1
            real=[x['qpos'] for x in logs]
            p=q[k][n];tr=in_plane(real);est=in_plane(p)
            def err(j):
                dy=(ang(p[j])-ang(p[0]))-(ang(real[j])-ang(real[0]))
                return [float(abs(est[j]-tr[j])),abs(math.atan2(math.sin(dy),math.cos(dy))),
                        *[float(abs(p[j,i]-real[j][i])) for i in range(7,13)]]
            errors={str(j):err(j) for j in range(100,num+1,100)}
            errors['end']=err(num);errors['pre']=err(num-1)
            act=[list(map(lambda a,b:abs(a-b),u,logs[100*j+1]['entered'])) for j,u in enumerate(pred[k][n]['actions']) if 100*j<num]
            assert act[0]==[0.,0.]
            d=gaps[k][n][:num]
            w[str(k)]=dict(nodes=errors,du=act,first=list(map(hit,d.T)),last=d[-1].tolist(),minimum=d.min(0).tolist(),
                         prev=d[-2].tolist(),entire=list(map(hit,gaps[k][n].T)))
        rows[n]=[count,tag,w]
    assert total==482808
    pairs={}
    archived=load(V/'INDEPENDENT.json')['findings']['pairs']
    for key,(names,_,signs,values,split) in archived.items():
        a,b=names;pa,pb=plans[a],plans[b]
        delta=pb[2][0]-pa[2][0]
        base=math.fsum(old[b][7][j]-old[a][7][j] for j in [1,2,3])
        ten=[t-s for s,t in zip(pa[2],pb[2])]
        truth=old[b][5]-old[a][5]
        assert abs(values[0]-truth)<1e-9
        pairs[key]=[names,[*values,delta,base+delta,math.fsum(ten)],ten,[pb[3]-pa[3],delta-(pb[3]-pa[3])],[y-x for x,y in zip(old[a][6],old[b][6])]]
    assert len(pairs)==858 and sha(snap)==pin
    # All truth values enter only after both full predicted-value snapshots exist within their own routes.
    prior82=load(R/'t1182_visible_score/INDEPENDENT.json')['findings']
    paired={};segments={}
    for n,(end,tag,w) in rows.items():
        old_end,old_tag,oldw=prior82['rows'][n]
        assert old_end==end and old_tag==tag
        def extract(e):
            def channels(v):
                return [v[0],v[1],max(v[2],v[4]),max(v[3],v[5],v[6],v[7])]
            return [e['first'][1],e['last'][1],e['minimum'][1],
                    channels(e['nodes']['100']) if '100' in e['nodes'] else [],channels(e['nodes']['pre'])]
        paired[n]={k:[extract(oldw[k]),extract(w[k])] for k in ['5','6']}
    def sign(x):return int(x>1e-10)-int(x< -1e-10)
    for k,z in pairs.items():
        if not k.endswith(('01','23')):continue
        a=prior82['pairs'][k]
        assert a[0]==z[0] and a[1][:6]==z[1][:6]
        h=archived[k][4][0];c=archived[k][4][2]
        vals=[h,c,*a[3],*z[3],z[1][0],a[1][7],z[1][7],a[1][8],z[1][8]]
        assert abs(h+c-z[1][3])<1e-9
        segments[k]=[vals,list(map(sign,vals))]
    assert len(segments)==286
    finish(out,'INDEPENDENT','COLD_SCORED',forecast=pin,read_main=False,physics=0,policy_queries=0,
           findings=dict(wheels=wheels,paired=paired,segments=segments,pairs=pairs,rows=rows,plans=plans,ticks_read=total))
if __name__=='__main__':run()
