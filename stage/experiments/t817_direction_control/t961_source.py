"""Acquire only explicitly scoped Liu et al. files from one git tree; no authors' code execution."""
from pathlib import Path
import fcntl,hashlib,io,json,subprocess,os,pickletools
from concurrent.futures import ThreadPoolExecutor
from t905_panel import fixed,base,leases,read,write,receipt
from t914_source import guard
HERE=Path(__file__).resolve()
ROOT=fixed.RUNS/'t961_gst_source'
COMMIT='390773137be04ed14e27620dc5fd7c5e1a5b1f62'
REPO='Shuijing725/CrowdNav_Prediction_AttnGraph'
NETWORK='trained_models/GST_predictor_rand/checkpoints/41665.pt'
DIR='gst_updated/results/100-gumbel_social_transformer-faster_lstm-lr_0.001-init_temp_0.5-edge_head_0-ebd_64-snl_1-snh_8-seed_1000_rand/sj/checkpoint'
GST=DIR+'/epoch_100.pt'
ARGS=DIR+'/args.pickle'
HASH={NETWORK:'a60bdd3b8ca84457497365133b9055c80d55b11c5a3bc76b28e38d4200cfd8ce',GST:'0f176bd724fdd3b16faeff02efdba43321e3a00719b277f05683711ad42657f2',
      ARGS:'bd979d84b241dbb4db1f3e0b8457940ea7cd92fc1369e1f42ccabc22bb35ff1e'}
def download(url):
    return subprocess.check_output(['curl','-fsSL','--max-time','25','--retry','1','--max-filesize','11000000',url])
def tensors(torch,np,src):
    assert hashlib.sha256(src[GST]).hexdigest()==HASH[GST]
    assert hashlib.sha256(src[NETWORK]).hexdigest()==HASH[NETWORK]
    assert set(torch.serialization.get_unsafe_globals_in_checkpoint(io.BytesIO(src[GST])))=={'numpy.core.multiarray.scalar','numpy.dtype'}
    with torch.serialization.safe_globals([(np._core.multiarray.scalar,'numpy.core.multiarray.scalar'),np.dtype,
                                           type(np.dtype('float64')),type(np.dtype('float32'))]):
        gst=torch.load(io.BytesIO(src[GST]),map_location='cpu',weights_only=True)
    nav=torch.load(io.BytesIO(src[NETWORK]),map_location='cpu',weights_only=True)
    assert gst['epoch']==100
    return nav,gst['model_state_dict']
def configuration(data):
    assert hashlib.sha256(data).hexdigest()==HASH[ARGS]
    ops=[(op.name,v) for op,v,_ in pickletools.genops(data) if op.name not in ('BINPUT','LONG_BINPUT')]
    assert ops[1]==('GLOBAL','argparse Namespace')
    assert [k for k,v in ops[:6]]==['PROTO','GLOBAL','EMPTY_TUPLE','NEWOBJ','EMPTY_DICT','MARK']
    assert [k for k,v in ops[-3:]]==['SETITEMS','BUILD','STOP']
    it=iter(ops[6:-3]);out={}
    for (k,name),(kind,v) in zip(it,it,strict=True):
        assert k=='BINUNICODE' and kind in ['BINUNICODE','BININT1','BININT2','BININT','BINFLOAT','NONE','NEWFALSE','NEWTRUE'],(name,kind,v)
        assert name not in out
        out[name]={'NEWFALSE':False,'NEWTRUE':True}.get(kind,v)
    assert out['pred_seq_len']==out['obs_seq_len']==5 and out['num_epochs']==100
    return out
def main():
    guard()
    assert not ROOT.exists()
    tree=json.loads(download(f'https://api.github.com/repos/{REPO}/git/trees/{COMMIT}?recursive=1'))
    assert tree['sha']==COMMIT and not tree['truncated']
    selected={}
    for m in tree['tree']:
        k=m['path']
        if m['type']!='blob':continue
        if k in (*HASH,'LICENSE','gst_updated/LICENSE','README.md','test.py','rl/evaluation.py','rl/vec_env/vec_pretext_normalize.py',
                  'gst_updated/scripts/wrapper/crowd_nav_interface_parallel.py','trained_models/GST_predictor_rand/arguments.py',
                  'trained_models/GST_predictor_rand/configs/config.py') or (k.endswith('.py') and k.startswith(('crowd_sim/','crowd_nav/policy/','gst_updated/src/gumbel_social_transformer/','rl/networks/'))):
            assert not k.startswith('/') and '..' not in Path(k).parts and m['mode'] in ['100644','100755']
            selected[k]=m
    assert set(HASH)<=set(selected) and sum(m['size'] for m in selected.values())<14*2**20
    def fetch(k):
        m=selected[k]
        b=download(f'https://raw.githubusercontent.com/{REPO}/{COMMIT}/{k}')
        assert len(b)==m['size'] and hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()==m['sha']
        if k in HASH:assert hashlib.sha256(b).hexdigest()==HASH[k]
        return k,b
    src={}
    with ThreadPoolExecutor(max_workers=5) as pool:
        for k,v in pool.map(fetch,selected):
            guard();src[k]=v
    import numpy as np,torch
    torch.set_num_threads(1)
    models=tensors(torch,np,src)
    counts=[]
    for model in models:
        assert all(torch.isfinite(v).all() for v in model.values())
        counts.append([len(model),sum(v.numel() for v in model.values())])
    assert counts==[[47,2502535],[20,67269]]
    config=configuration(src[ARGS])
    guard();ROOT.mkdir()
    for k,b in src.items():
        p=ROOT/k
        p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('xb') as f:f.write(b)
    write(ROOT/'TREE.json',dict(commit=COMMIT,files=selected,parameters=config,tensor_counts=counts,weights=HASH))
    receipt([HERE,base.DOC/'COMPARISON_CROWD_SOURCES_20261215.md',*sorted(f for f in ROOT.rglob('*') if f.is_file())],ROOT/'LOCAL_READBACK.json')
    print('SOURCE_VERIFIED',len(src),counts)
if __name__=='__main__':
    with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
