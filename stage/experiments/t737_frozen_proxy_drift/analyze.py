"""Fixed-data, frozen-policy forward diagnosis. Never reconstruct an update."""
from pathlib import Path
import copy,fcntl,gzip,hashlib,importlib.util,json,os,subprocess,sys,time,traceback
ROOT=Path(__file__).resolve().parents[3];HERE=Path(__file__).resolve().parent
OUT=ROOT/'stage/runs/t737_frozen_proxy_drift';DOC=ROOT/'stage/docs/day_20261126/t737'
SOURCES={}
def source(path):
    path=Path(path);v=hashlib.sha256(path.read_bytes()).hexdigest()
    if str(path) in SOURCES:assert SOURCES[str(path)]==v
    SOURCES[str(path)]=v;return path
def read(path):return json.loads(source(path).read_text())
def save(path,data):
    with path.open('x') as f:json.dump(data,f,ensure_ascii=False,indent=2);f.write('\n')

def main():
    started=time.time();assert not (OUT/'DONE.json').exists()
    auth=read(DOC/'AUTHORIZATION.json');deadline=started+auth['max_seconds']
    for unit in ['stage-t735.service','stage-t735-offline-finalizer.service','stage-t736.service','stage-t736-offline-finalizer.service','stage-t736-finalizer-metadata-recovery.service']:
        state=subprocess.check_output(['systemctl','--user','show',unit,'-p','MainPID','-p','ActiveState'],text=True)
        assert 'MainPID=0' in state and ('ActiveState=inactive' in state or 'ActiveState=failed' in state)
    final=read(ROOT/'stage/runs/t736_frozen_acquisition_probe/SEALED.json')
    assert all(not Path('/proc',str(pid)).exists() for pid in final['scientific_pids'])
    lock=(ROOT/'stage/runs/.stage_writer.lock').open('a+b');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    sys.path.insert(0,str(ROOT/'stage/experiments/t735_plastic_acquisition'))
    import t735_learning as L
    L.torch.set_num_threads(1);L.torch.use_deterministic_algorithms(True)
    import mujoco
    def forbidden(*a,**k):raise AssertionError('No T737 native/gradient/optimizer')
    mujoco.mj_step=forbidden;L.torch.Tensor.backward=forbidden;L.torch.autograd.grad=forbidden;L.torch.optim.Adam.step=forbidden
    spec=importlib.util.spec_from_file_location('t737_resource_guard',ROOT/'stage/experiments/t698_cross_representation_success/t698_resources.py')
    R=importlib.util.module_from_spec(spec);spec.loader.exec_module(R)
    def guard():
        assert time.time()<deadline-3;R.resources()
    guard()
    p=read(ROOT/'stage/runs/t735_plastic_acquisition/protocol.json');ref=p['_study_data'];assert source(ref['path']) and SOURCES[ref['path']]==ref['sha256'];p.update(read(ref['path']))
    train=ROOT/'stage/runs/t735_plastic_acquisition/train'
    bc=read(train/'BC.json');first=read(train/'ROUNDS.json')[0]
    for model in [bc['model'],first['model']]:assert source(model['path']) and SOURCES[model['path']]==model['sha256']
    before=L.A.frozen(p,bc['model']['path']);after=L.A.frozen(p,first['model']['path'])
    assert before.phash()==bc['model']['policy_hash'] and after.phash()==first['model']['policy_hash']
    # Read the existing BC boundary Value for forward use only; no optimizer or
    # training state is loaded into a learner and no old audit is repaired.
    state=read(train/'BC.json')['state'];assert source(state['path']) and SOURCES[state['path']]==state['sha256']
    checkpoint=L.torch.load(__import__('io').BytesIO(gzip.decompress(Path(state['path']).read_bytes())),map_location='cpu',weights_only=True)
    with L.torch.random.fork_rng(devices=[]):
        value=L.torch.nn.Sequential(L.torch.nn.Linear(184,64),L.torch.nn.Tanh(),L.torch.nn.Linear(64,1)).double()
    value.load_state_dict(checkpoint['value']);value.requires_grad_(False)
    assert not value[-1].weight.any() and not value[-1].bias.any()
    manifest=source(train/'cases.jsonl.gz');rows=[json.loads(x) for x in gzip.decompress(manifest.read_bytes()).decode().splitlines()]
    rows=[r for r in rows if r['role']=='fresh0'];assert len(rows)==24
    target=[];data=[];per=[];forward_calls=0
    with L.torch.no_grad():
        for row in rows:
            guard();assert source(row['path']) and SOURCES[row['path']]==row['sha256']
            with L.np.load(row['path'],allow_pickle=False) as a:
                assert row['loaded_model_sha256']==bc['model']['sha256']
                x=L.torch.tensor(a['states']);mu0,f0=L.sequence(before,x);mu1,f1=L.sequence(after,x);forward_calls+=2
                raw=L.torch.tensor(a['raw_actions']);atom=L.torch.tensor(a['atom']);old=L.torch.tensor(a['logp'])
                assert float((mu0-L.torch.tensor(a['locations'])).abs().max())<1e-10
                assert float((L.Density.density(mu0,raw,atom,p['raw_sigma'])-old).abs().max())<1e-8
                assert not a['ownership'].any() and a['stochastic'].all() and not a['end_flags'][:-1].any() and a['end_flags'][-1].sum()==1
                discount=L.torch.tensor(p['gamma_native']**a['native_counts']);discount[-1]=0
                returns=L.returns(L.torch.tensor(a['rewards']),discount)
                adv=returns-value(f0)[:,0];target.append(adv)
                logratio=L.Density.density(mu1,raw,atom,p['raw_sigma'])-old;ratio=logratio.exp()
                kl=.5*((mu1-mu0)/L.torch.tensor(p['raw_sigma'])).square().sum(-1)
                data.append(dict(adv=adv,delta=logratio,ratio=ratio,rawKL=kl))
                per.append(dict(id=row['job_id'],seed=row['seed'],safe=bool(row['success'] and not row['collision'] and not row.get('field_boundary',False)),
                    decisions=len(x),return_mean=float(returns.mean()),raw_Gaussian_KL_mean=float(kl.mean()),
                    augmented_sample_KL_mean=float(((ratio-1)-logratio).mean()),clip_fraction=float(((ratio-1).abs()>.2).double().mean()),
                    mean_abs_location_shift=(mu1-mu0).abs().mean(0).tolist(),max_abs_location_shift=float((mu1-mu0).abs().max()),
                    mean_hidden_l2=float((f1[:,:64]-f0[:,:64]).norm(dim=1).mean()),
                    saturation_before=(mu0.abs()>=.95).double().mean(0).tolist(),saturation_after=(mu1.abs()>=.95).double().mean(0).tolist()))
        alladv=L.torch.cat(target);mean=alladv.mean();std=alladv.std(unbiased=False).clamp_min(1e-8)
        adv=(alladv-mean)/std;ratio=L.torch.cat([g['ratio'] for g in data]);delta=L.torch.cat([g['delta'] for g in data]);kl=L.torch.cat([g['rawKL'] for g in data])
        pg_before=float(-adv.mean());pg_after=float(-L.torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean())
        demos=read(ROOT/'stage/docs/day_20261126/NEXT_AFTER_T734_SOURCE_INVENTORY.json')['candidate_training_sources'];errors=[]
        for row in demos:
            guard();assert source(row['path']) and SOURCES[row['path']]==row['sha256']
            with L.np.load(row['path'],allow_pickle=False) as a:
                x=L.torch.tensor(a['states']);y=L.torch.tensor(a['actions']);mu0,_=L.sequence(before,x);mu1,_=L.sequence(after,x);forward_calls+=2
                errors.append(dict(id=row['id'],before=float(L.action_loss(mu0,y).mean()),after=float(L.action_loss(mu1,y).mean())))
    layer={}
    for key,v in before.state_dict().items():
        other=after.state_dict()[key];group=key.split('.')[0];r=layer.setdefault(group,dict(elements=0,delta_square=0.,before_square=0.,max_abs_delta=0.))
        r['elements']+=v.numel();r['delta_square']+=float((other.double()-v.double()).square().sum());r['before_square']+=float(v.double().square().sum());r['max_abs_delta']=max(r['max_abs_delta'],float((other.double()-v.double()).abs().max()))
    for r in layer.values():r['delta_l2']=r['delta_square']**.5;r['relative_l2']=r['delta_l2']/max(r['before_square']**.5,1e-15)
    demo0=sum(r['before'] for r in errors)/12;demo1=sum(r['after'] for r in errors)/12
    result=dict(state='COMPLETE_FORWARD_ONLY',source_training_audit='MISSING_UNCHANGED',new_native=0,new_gradients=0,new_optimizer=0,
        full_history_forward_calls=forward_calls,rollouts=24,decisions=len(adv),old_value_initial_output_exact_zero=True,
        raw_advantage_mean=float(mean),raw_advantage_std=float(std),policy_loss_before=pg_before,policy_loss_after=pg_after,
        demo_loss_before=demo0,demo_loss_after=demo1,demo_loss_ratio=demo1/demo0,
        combined_loss_before=pg_before+.1*demo0,combined_loss_after=pg_after+.1*demo1,
        raw_Gaussian_KL_mean=float(kl.mean()),raw_Gaussian_KL_max=float(kl.max()),
        raw_Gaussian_KL_p50_p95_p99=L.torch.quantile(kl,L.torch.tensor([.5,.95,.99],dtype=L.torch.float64)).tolist(),
        augmented_sample_KL=float(((ratio-1)-delta).mean()),sample_clip_fraction=float(((ratio-1).abs()>.2).double().mean()),
        ratio_min=float(ratio.min()),ratio_max=float(ratio.max()),ratio_mean=float(ratio.mean()),
        per_episode=per,per_demo=errors,layer_parameter_change=layer,
        exact_formula_scope='raw Gaussian KL is latent distribution comparison/upper bound after deterministic coarsening; sample KL on old finite behavior histories is a diagnostic, not a deployment guarantee',
        source_model_sha_before=bc['model']['sha256'],source_model_sha_after=first['model']['sha256'],
        first_block_Actor_updates=4,no_component_cause_identified=True,elapsed_seconds=time.time()-started)
    guard()
    for path,h in SOURCES.items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==h
    save(OUT/'ANALYSIS.json',result);save(OUT/'SOURCE_SHA.json',SOURCES)
    lp=ROOT/'stage/docs/weekend_20261120_23/LEDGER.json';ledger=json.loads(lp.read_text());entry=next(x for x in ledger['new_thursday_experiments'] if x['id']=='T737')
    entry.update(state='COMPLETE_FORWARD_ONLY',actual_seconds=time.time()-started,source_count=len(SOURCES),native=0,gradients=0,optimizer=0)
    tmp=lp.with_suffix('.t737.tmp');tmp.write_text(json.dumps(ledger,ensure_ascii=False,indent=2)+'\n');tmp.replace(lp)
    save(OUT/'DONE.json',dict(state='COMPLETE',pid=os.getpid(),elapsed_seconds=time.time()-started,new_native=0,new_gradients=0,new_optimizer=0,source_count=len(SOURCES)))
    print(json.dumps({k:v for k,v in result.items() if k not in ['per_episode','per_demo','layer_parameter_change']}),flush=True)

if __name__=='__main__':
    try:main()
    except BaseException:save(OUT/'ERROR.json',dict(error=traceback.format_exc(),epoch=time.time(),originals_preserved=True));raise
