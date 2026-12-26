"""Producer path reads original decisions, then after freeze checks actual segment support on GPU."""
from t1168_io import *
import numpy as np
from collections import defaultdict
from itertools import combinations
def train(out):
    import t1091_r1_exporter as x
    old=[]
    keys=set()
    wide={}
    for z in read('TRAIN'):
        n=z['layout_family_id']
        assert x.partition(n)=='TRAIN'
        k=z['decision_index']
        a=z['action_normalized']
        if z['eligible_regression']:old.append([n,k,*a])
        keys.add((z['observation_hash'],z['action_hash']))
        if k==5 and z['start_id'].endswith('V0') and z['branch'] in range(1,5):wide[n+str(z['branch'])]=a
    assert len(keys)==2214
    refs=load(C/'REGISTRATION.json')
    new=[]
    rows={}
    groups=defaultdict(list)
    for ep in sorted((C/'physical').glob('slot*/T1097*-B*')):
        z=load(ep/'DONE.json')
        ds=list(map(json.loads,(ep/'decisions.jsonl').read_text().splitlines()))
        name=z['name']
        n=refs['cards'][name]['layout']
        assert x.partition(n)=='TRAIN'
        t=refs['table'][str(z['b']-1000)]
        assert name in t['starts'] and ds[5]['command']['a']==t['a']
        ok=z['status'] in ('arrival','timeout') and not any(z['rows'][0]['horizons'][2]['prior_below'])
        ok=ok and all(min(w['r1']['c_f_mm'],w['r1']['c_r_mm'])>=50 for w in z['rows'])
        groups[name+':'+str(t['t'])].append((z['b'],z['rows'][0]['rtg'],int(ok),int(z['status']!='collision')))
        for w in z['rows']:
            k=w['k']
            d=ds[k]
            a=d['command']['a']
            h=x.digest([u['frame']['packet'] for u in ds[k-5:k+1]])
            key=(h,x.digest(a))
            assert key==(d['observation_hash'],d['action_hash']) and key not in keys
            keys.add(key)
            l=w['r1']
            role=w['horizons'][2]['cause'] if l['collision'] else 'none' if l['window_complete'] else 'censored'
            if l['eligible_regression']:new.append([n,k,*a])
            rows[ep.name+':'+str(k)]=[h,a,l['observed_steps'],role,[l['c_f_mm'],l['c_r_mm']],w['rtg'],z['status'],z['steps'],ok]
    def q95(items):
        a=np.unique(np.asarray([q[2:] for q in items]),axis=0)
        d=np.linalg.norm(a[:,None,:]-a[None,:,:],axis=-1)
        np.fill_diagonal(d,np.inf)
        j=int(np.ceil(.95*len(a)))-1
        return [len(a),float(np.partition(d.min(1),j)[j])]
    pairs={}
    contrast={}
    for g,v in groups.items():
        data=np.array(sorted(v))[:,1:]
        assert len(data)==4
        for i,j in combinations(range(4),2):
            z=data[j]-data[i]
            pairs[g+':'+str(i)+str(j)]=np.where(abs(z)<=1e-10,0,np.sign(z)).astype(int).tolist()
        contrast[g]=[float(np.dot([1,-1,-1,1],data[:,0])),
           pairs[g+':02'][0]*pairs[g+':13'][0]==-1,pairs[g+':01'][0]*pairs[g+':23'][0]==-1]
    finish(out,'TRAIN','PRIMARY_TRAIN_ONLY',findings=dict(rows=rows,old=sorted(old),new=sorted(new),wide=wide,
        pairs=pairs,contrast=contrast,N=q95(new),U=q95(new+old)))
def geo(out):
    from t1148_rank import segment
    import torch as t
    def vec(a):return t.tensor(a,dtype=t.float64,device='cuda')
    for p,q,centers,ok in [(0,2,[0,2],True),(0,2.01,[0,2.01],False),(0,0,[0],True),(2,2,[0],False)]:
        assert segment(t,vec([[p,0]]),vec([[q,0]]),vec([[c,0] for c in centers]),1.)[1]==[ok]
    assert load(out/'FREEZE.json')['status']=='TRAIN_SEALED_BEFORE_DEV'
    f=load(out/'TRAIN.json')['findings']
    dev=sorted(read('DEVELOPMENT'),key=lambda z:z['row_hash'])
    early=[z for z in dev if z['decision_index']==5]
    assert len(early)==243 and len(dev)==837 and all(z['query']==z['action_normalized'] for z in early if z['branch']==0)
    src=vec([z['query'] for z in early])
    dst=vec([z['action_normalized'] for z in early])
    actions=vec([z[key] for z in dev for key in ('action_normalized','query')])
    def nearest(a,c):return t.cdist(a,c,compute_mode='donot_use_mm_for_euclid_dist').amin(1).tolist()
    directions=sorted(load(R/'t1165_alias_connectivity/MAIN.json')['findings']['pairs'])
    output={}
    for case in ['N','U','strict']:
        health()
        data=f['new']+([] if case=='N' else f['old'])
        radius=min(RAD,f['U'][1]) if case=='strict' else RAD
        def k5(leave):return vec(sorted(set((p,q) for n,k,p,q in data if k==5 and n!=leave)))
        cloud=vec(sorted(set((p,q) for _,_,p,q in data)))
        near=nearest(actions,cloud)
        b,ok=segment(t,src,dst,k5(None),radius)
        flags={}
        for z,d,q in zip(dev,near[::2],near[1::2],strict=True):
            flags[z['row_hash']]=[d,d<=radius,q,q<=radius]
        for z,v,line in zip(early,b,ok,strict=True):flags[z['row_hash']].extend([v,v<=radius,line])
        lines={key:[] for key in directions}
        for exclude in [None]+sorted({s.split(':')[0] for s in directions}):
            keys=[s for s in directions if not exclude or s.split(':')[0]==exclude]
            def arm(i):return vec([f['wide'][s.split(':')[0]+s[i]] for s in keys])
            a,v=arm(-2),arm(-1)
            centers=k5(exclude)
            d2,straight=segment(t,a,v,centers,radius)
            for key,x,y,z in zip(keys,nearest(a,centers),d2,straight,strict=True):
                lines[key].append([x<=radius,y<=radius,z])
        output[case]=dict(rows=flags,lines=lines)
    finish(out,'MAIN','PRIMARY_SUPPORT',findings=output,device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated())
if __name__=='__main__':
    role=os.environ['STAGE_ROLE']
    (train if role=='TRAIN' else geo)(start(role))
