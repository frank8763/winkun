"""T970. All labels are measured full-window outcomes. No learned readout or policy."""
import math,os,subprocess
import numpy as np
from t952_trial import fixed,read,write
from t968_analysis import ARMS,category
from t969_analysis import query_gpu,UUID

def assignment():
    bins=[[] for _ in range(16)]
    for j in range(512):
        b,k=divmod(j,16);bins[(k-b)%16].append(j)
    for i in [0,1,2,3,4,5,7,8,9,10,11,12,13]:
        bins[i].append(bins[6].pop())
    loc={j:(s,n) for s,lst in enumerate(bins) for n,j in enumerate(lst)}
    assert sorted(loc)==list(range(512)) and len(set(loc.values()))==512
    return bins,loc
BINS,LOC=assignment()

def reference():
    f=fixed.RUNS/'t948_lead/fit/RESULT.json'
    assert fixed.sha(f)=='8a9d3280fe8acf1de66b1cd338a7a85a788f22edd4912cbc8a90e64ffec0d6cf'
    decel=read(f)['deceleration']
    folder=fixed.RUNS/'t966_control/measure'
    speed=[];distance=[];keys=[]
    for path in sorted(folder.glob('slot*/*/DONE.json')):
        r=read(path)
        if r['arm']!='brake_minus':continue
        keys.append(r['key']);root=path.parent
        for n in ['physics.f64','trace.npz']:assert fixed.sha(root/n)==r['hashes'][n]
        with np.load(root/'trace.npz',allow_pickle=False) as z:b=z['poses'][0,:2].copy()
        states=np.fromfile(root/'physics.f64',dtype='<f8',count=17000).reshape(1000,17)
        xy=np.vstack([b,states[:,:2]])
        speed.append(float(np.linalg.norm(np.diff(xy,axis=0),axis=1).max()/.002))
        distance.append(math.dist(b,xy[100]))
    assert len(set(keys))==64 and max(speed)<.12 and max(distance)<.020
    stop=.12*.2+.12**2/(2*decel)
    width=.18-(.030+.024+.086*.4)
    proxy=math.hypot(width,.196+.342-.0075*.4-.305)-.196
    assert proxy>.05 and .125-stop>.05
    return dict(prefixes=64,peak_observed_m_s=max(speed),first_interval_max_m=max(distance),design_speed=.12,
        delay_s=.2,deceleration=decel,full_stop_reference_m=stop,wheel_proxy_m=proxy)

def describe(data,d,cold):
    roots=data['roots'];labels={};pairs={};arms={}
    for k in sorted(roots):
        r=roots[k];a=[r['arms'][j] for j in ARMS]
        safe=[e['clear'] for e in a];pre=min(e['pre_gap'] for e in a)
        assert all(e['pre_gap']==pre for e in a)
        forced=[pre>=.05 and e['hold_completed'] and e['forced_min']>=.05 and not(e['hit'] and not e['continued']) for e in a]
        later=[not e['hit'] and e['outcome']=='timeout' and min(e['gap'])>=.05 for e in a]
        if cold:
            assert all(v==(pre>=.05 and post) and v<=t for v,t,post in zip(safe,forced,later))
            assert sum(safe)==sum(e['full_min']>=.05 and not e['hit'] and e['steps']==2400 for e in a)
        rescue=[j for j in (0,1) if a[j]['stopped'] and safe[j+2]]
        labels[k]=dict(category=category(safe),hold=category(forced),post=category(later),prefix_m=pre,
            pattern=''.join(str(int(b)) for b in safe),rescue=rescue,steer=(safe[0]!=safe[1] or safe[2]!=safe[3]),
            stopped_prefix=r['parked'],layout=r['layout'],seen_at=r['seen_at'],first_tick=r['first_tick'])
    for i in range(64):
        k=f'P{i:03d}';a,b=[roots[k+j] for j in 'ab'];u,v=[z['signatures'] for z in (a,b)]
        checks={t:u[t]==v[t] for t in ('body','anchors','last','other')}
        checks['history']=u['earlier']!=v['earlier']
        def flip(field):return {labels[k+j][field] for j in 'ab'}=={'brake','drive'}
        pairs[k]=dict(checks=checks,matched=all(checks.values()),opposite=flip('category'),hold=flip('hold'),
           after_only=flip('category') and not flip('hold'),layout=a['layout'],parked=a['parked'])
    for j in ARMS:
        a=[v['arms'][j] for v in roots.values()]
        arms[j]=dict(contacts=sum(bool(o['hit']) for o in a),completed=sum(o['outcome']=='timeout' for o in a),
            stopped=sum(o['stopped'] for o in a),clear=sum(o['clear'] for o in a),continued=sum(o['continued'] for o in a),
            steps=sum(o['steps'] for o in a),contact_in_hold=sum(bool(o['hit']) and not o['continued'] for o in a))
    groups={}
    for name in ['all','flank','cross_front','cross_back','parked','moving']:
        keys=[k for k,a in pairs.items() if name in ('all',a['layout'],'parked' if a['parked'] else 'moving')]
        v=[labels[k+j] for k in keys for j in 'ab']
        groups[name]=dict(pairs=len(keys),matched=sum(pairs[k]['matched'] for k in keys),
            opposite=sum(pairs[k]['opposite'] for k in keys),during=sum(pairs[k]['hold'] for k in keys),
            after_only=sum(pairs[k]['after_only'] for k in keys),prefix_below=sum(z['prefix_m']<.05 for z in v),
            min_prefix_m=min(z['prefix_m'] for z in v),rescues=sum(bool(z['rescue']) for z in v),
            steer=sum(z['steer'] for z in v),post_only=sum(z['category']=='neither' and z['post']!='neither' for z in v),
            **{cat:sum(z['category']==cat for z in v) for cat in ('brake','drive','both','neither')})
    v=groups['all']
    gate=dict(matched=v['matched']==64,clean=v['prefix_below']==0,brake=v['brake']>=16,
              drive=v['drive']>=16,opposite=v['opposite']>=12,neither=v['neither']>=4,rescue=v['rescues']>=1)
    return dict(labels=labels,pairs=pairs,arms=arms,groups=groups,quality=gate['matched'],gate=gate,passed=all(gate.values()))

def verify_raw(out,score,guard):
    # New process, different aggregation from the role that built the branch table.
    meta=query_gpu()
    if meta['enabled']:
        import torch
        torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.15,0)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.use_deterministic_algorithms(True)
    roots=score['data']['roots'];groups=score['analysis']['groups'];expected=score['analysis']['labels']
    counts={};pairs=0;records=[];frames=0
    for block in range(8):
        guard()
        x=np.full((16,4,2401),np.inf);contact=np.zeros((16,4),bool)
        for i in range(16):
            idx=16*block+i;key=f'P{idx//2:03d}'+'ab'[idx%2]
            for j,arm in enumerate(ARMS):
                slot,h=LOC[128*j+idx];ep=out/'measure'/f'slot{slot}'/str(h)
                row=read(ep/'DONE.json');f=ep/'geometry.npy'
                assert row['key']==key and row['arm']==arm and fixed.sha(f)==row['hashes']['geometry.npy']
                g=np.load(f,allow_pickle=False)
                assert len(g)==row['steps']+1 and len(g)<=2401
                contact[i,j]=bool(row['contacts']);x[i,j,:len(g)]=g[:,20:23].min(1)
                assert contact[i,j] or len(g)==2401
                frames+=len(g)
        values=x.min(2);ok=(values>=.05)&~contact
        if meta['enabled']:
            z=torch.as_tensor(x,device='cuda');mins=z.amin(dim=2)
            valid=(mins>=.05)&~torch.as_tensor(contact,device='cuda')
            assert np.array_equal(mins.cpu().numpy(),values) and np.array_equal(valid.cpu().numpy(),ok)
        for i in range(16):
            idx=16*block+i;key=f'P{idx//2:03d}'+'ab'[idx%2]
            lab=['neither','brake','drive','both'][int(ok[i,:2].any())+2*int(ok[i,2:].any())]
            assert lab==expected[key]['category']
            assert expected[key]['pattern']==''.join('1' if v else '0' for v in ok[i])
            if i%2:pairs+=int((lab,records[-1]['label']) in [('brake','drive'),('drive','brake')])
            counts[lab]=counts.get(lab,0)+1
            records.append(dict(key=key,label=lab,full_min_m=values[i].tolist()))
    for name in ('neither','brake','drive','both'):assert counts.get(name,0)==groups['all'][name]
    assert pairs==groups['all']['opposite'] and frames==score['data']['physics']+512
    if meta['enabled']:meta.update(device=torch.cuda.get_device_name(),precision='float64',peak_bytes=torch.cuda.max_memory_allocated())
    return dict(state='RAW_CHECK_PASS',gpu=meta,frames=frames,counts=counts,pairs=pairs,records=records)

