"""Shared storage, causal packet projection, time and identity checks only."""
from t1205_r1b_register import *
import gzip, numpy as np, re
MODEL=R/'t1128_factory/ASSEMBLY_CONTRACT.json'
def put_array(out,role,label,x,pins):
    assert np.isfinite(x).all()
    p=out/(role+'_'+label+'.npy')
    with p.open('xb') as f:
        np.save(f,x,allow_pickle=False)
        f.flush();os.fsync(f.fileno())
    assert np.array_equal(x,np.load(p,allow_pickle=False))
    pins[rel(p)]=sha(p)

def arr(out,tag,label):
    p=out/(tag+'_'+label+'.npy')
    assert sha(p)==load(out/(tag+'.json'))['arrays'][rel(p)]
    return np.load(p,allow_pickle=False)

def digest(a):
    return hashlib.sha256(json.dumps(a,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def causal(path,lo,hi):
    # Parse allowlisted flat arrays and hashes only. No state witnesses.
    seq=[]
    with path.open('rb') as fp:
        next(fp)
        for k in range(1,7):
            b=next(fp)
            def val(tag,pattern):
                a=re.findall(b'"'+tag+b'":('+pattern+b')',b)
                assert len(a)==1,tag
                return json.loads(a[0])
            assert val(b'k',b'[0-9]+')==k
            # Last outer step/time follow the inner measurement history.
            frame=b.split(b'"packet":',1)[1].split(b'"query":',1)[0]
            assert int(re.findall(rb'"step":([0-9]+)',frame)[-1])==100*k
            assert abs(float(re.findall(rb'"time":([0-9.eE+-]+)',frame)[-1])-.2*k)<1e-10
            seq.append(val(b'packet',rb'\[[^\]]+\]'))
        a=val(b'a',rb'\[[^\]]+\]')
        key=[val(t,b'"[a-f0-9]{64}"') for t in (b'observation_hash',b'action_hash')]
    assert key==[digest(seq),digest(a)] and len(a)==2 and max(map(abs,a))<=1
    h=np.asarray(seq)
    assert h.shape==(6,120) and (h>=lo).all() and (h<=hi).all()
    return h,np.asarray(a),key

def logs(out,src,kind,keys):
    train=kind=='fit'
    fence='CHECK_BASE' if train else 'CHECK_GAP'
    assert load(out/(fence+'.json'))['status']=='SEALED'
    if train:assert not (out/'COLD_GAP_START.json').exists()
    buf=np.zeros((len(keys),300,13))
    buf[:,:,3]=1.
    lengths=[];labels=[]
    for j,n in enumerate(keys):
        if j%80==0:health()
        p=(ROOT/src['files'][kind][n]).with_name('ticks.jsonl.gz')
        assert (orig if train else C) in p.parents
        with gzip.open(p,'rb') as f:
            for i,line in enumerate(f,1):
                if i<600:continue
                assert i<=900
                if i<900:
                    z=json.loads(line.split(b'"qpos":',1)[1].split(b']',1)[0]+b']')
                    buf[j,i-600]=z[:13]
                assert int(line.split(b'"step":',1)[1].split(b',',1)[0])==i
                assert abs(float(line.split(b'"time":',1)[1].split(b'}',1)[0])-i*.002)<1e-10
                last=line
        assert 600<i<=900
        lengths.append(i-600)
        if not train:
            end=json.loads(last)
            contact=end['contact']
            assert len(contact)<=1 and end['status']==('collision' if contact else 'timeout')
            labels.append(['none','front','rear'][1+int(contact[0].split('_')[-1]) if contact else 0])
        # The endpoint after the last observed person time is never a supervision target.
        if i<900:buf[j,i-600]=[0,0,0,1]+[0]*9
    if not train:assert sum(lengths)+600*len(keys)==482808
    return buf,np.array(lengths),labels

def archive(cold):
    tag='COLD6' if cold else 'MAIN6'
    f=load(grid/(tag+'.json'))
    verify(f['arrays'])
    q=np.load(grid/(tag+'.npy'),allow_pickle=False)
    assert q.shape==(572,301,13)
    return f['findings'],q
