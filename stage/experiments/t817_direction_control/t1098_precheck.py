"""Second pass from the raw decision logs, without calling the producer feature extractor."""
import numpy as np
import hashlib,math,json,collections,itertools
from t1098_data import D,S,x,Path,sha
def cold_features(hist):
    tracks=[[],[]]
    for index,obs in enumerate(hist):
        for side in [-1,1]:
            hits=[]
            for angle,d in zip(np.linspace(-3*np.pi/4,3*np.pi/4,48,dtype='f4'),obs[:48]):
                if side*angle>0 and 0<6*d<1.5:
                    hits.append(complex(math.cos(angle),math.sin(angle))*6*d)
            if len(hits)<2:continue
            a,b=hits[0],hits[-1]
            if not 1.e-6<abs(a-b)<=.44001:continue
            mid=(a+b)*.5
            offset=(b-a)*1j/abs(b-a)*math.sqrt(max(0,.0484-abs(b-a)**2/4))
            pt=max([mid-offset,mid+offset],key=abs)+.48
            tracks[int(pt.real<.15)].append([(index-5)/5,pt.real,abs(pt.imag),side])
    out=[]
    for group in tracks:
        if len(group)<2:out.extend([0,.8,0,.21,0,0]);continue
        t,u,v,sg=np.array(group).T
        m,b=np.linalg.lstsq(np.column_stack([t,np.ones(len(t))]),np.stack([u,v],1),rcond=None)[0]
        out.extend([*b,m[0],-m[1],sg[-1],len(group)/6])
    a=hist[-1]
    return [out[j+1]-out[j+3]*h-.525 for h in (.6,.8) for j in [0,6]]+out+[a[48],a[49],*a[53:56],*a[112:119]]
def main(guard):
    for p,h in x.read(D/'RESULT.json')['files'].items():assert sha(x.ROOT/p)==h
    for p,h in x.read(D/'inputs.json').items():assert sha(x.ROOT/p)==h
    raw=x.read(S/'cold/AUTH.json')['pins']
    split=x.read(S/'split_manifest.json')
    for f in itertools.chain(*split.values()):
        j=int.from_bytes(hashlib.sha256(('T1091-R1-layout-split-v1|'+f).encode()).digest(),'big')%100
        assert f in split['TRAIN' if j<60 else 'CALIBRATION' if j<75 else 'DEVELOPMENT' if j<85 else 'HOLDOUT']
    obs=set()
    ids=set()
    own={}
    fam=collections.defaultdict(set)
    train=set()
    err=0
    dec=None
    old=None
    cache={}
    starts=collections.defaultdict(set)
    def digest(z):return hashlib.sha256(json.dumps(z,ensure_ascii=False,allow_nan=False,separators=(',',':'),sort_keys=True).encode()).hexdigest()
    for line in (D/'manifest.jsonl').open():
        guard.check()
        r=json.loads(line)
        key=r.pop('row_hash')
        assert key not in ids and digest(r)==key
        ids.add(key)
        f=r['layout_family_id']
        assert f in split[r['split']] and r['split']!='HOLDOUT' and r['start_id'].startswith(f+'-V')
        fam[r['split']].add(f)
        for p,h in r['source'].items():assert h==raw[p]
        if r['episode_id'] not in cache:
            p=next(x.ROOT/k for k in r['source'] if k.endswith('decisions.jsonl'))
            assert p.parent.name==r['episode_id']
            cache[r['episode_id']]=([json.loads(l) for l in p.open()],x.read(p.parent/'DONE.json'))
        ds,z=cache[r['episode_id']]
        k=r['decision_index']
        h=[d['frame']['packet'] for d in ds[k-5:k+1]]
        assert r['sensor_times_s']==[d['frame']['time'] for d in ds[k-5:k+1]]
        assert r['decision_time_s']==ds[k]['frame']['time']==r['sensor_times_s'][-1]
        assert digest(h)==r['observation_hash'] and digest(ds[k]['command']['a'])==r['action_hash']==digest(r['action_normalized'])
        assert r['query']==ds[k]['query'] and r['branch']==z['b']
        err=max(err,float(np.max(np.abs(np.array(cold_features(h))-r['feature']))))
        label=r['label']
        future=z['rows'][k-5]
        win=future['horizons'][2]
        assert label['rtg']==future['rtg'] and digest(label)==r['label_hash']
        assert label['cause']==win['cause'] and label['full']==win['full'] and label['y']==win['y']
        assert label['front_mm']==future['r1']['c_f_mm'] and label['rear_mm']==future['r1']['c_r_mm']
        assert label['prior_below']==win['prior_below'] and label['censored']==win['censored']
        pair=r['observation_hash'],r['action_hash']
        assert pair not in obs
        obs.add(pair)
        assert own.setdefault(pair[0],f)==f
        if k==5:starts[(r['start_id'],pair[0])].add(z['b'])
        if r['split']=='TRAIN' and label['full']:train.add(tuple(r['action_normalized']))
    assert len(starts)==144 and all(b==set(range(9)) for b in starts.values())
    assert len(ids)==x.read(S/'cold/RESULT.json')['rows'] and err<1e-9
    assert all(set(split[k])==v for k,v in fam.items())
    near=sorted(min(math.dist(a,b) for b in train if a!=b) for a in train)
    d=near[math.ceil(.95*len(near))-1]
    assert abs(d-x.read(D/'support_contract.json')['d_max'])<1e-12
    report=dict(status='PASS',features_max_error=err,source_rows=len(ids),unique_history_action=len(obs),families={k:len(v) for k,v in fam.items()},
      starts=len(starts),complete_train_actions=len(train),d_max=d,split_sha=sha(S/'split_manifest.json'),producer=sha(D/'RESULT.json'),
      resources=guard.stats(),source=sha(Path(__file__)),**x.BASE)
    x.write(D/'INDEPENDENT.json',report)
    print(report)
if __name__=='__main__':
    with x.locked():main(x.Guard())
