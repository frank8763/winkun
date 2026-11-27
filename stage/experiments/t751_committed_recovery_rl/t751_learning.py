"""One raw-latent episodic peer-baseline update, never PPO or a critic."""
from pathlib import Path
import copy, gzip, io, math
import t751_acquisition_native as RN
from objective import components
A=RN.A; torch,np,digest=A.torch,A.np,A.digest


def load(path):
    return torch.load(io.BytesIO(gzip.decompress(Path(path).read_bytes())),map_location='cpu',weights_only=False)


def fixed_hash(q):
    return digest({k:v for k,v in q.state_dict().items() if not k.startswith('replay_head.')})


def make(p):
    q=A.frozen(p,p['initial_recovery']['path']); q.requires_grad_(False); q.replay_head.requires_grad_(True)
    assert sum(v.numel() for v in q.parameters() if v.requires_grad)==20198
    ao=torch.optim.Adam(q.replay_head.parameters(),lr=p['actor_lr'],foreach=False,fused=False)
    assert not ao.state
    return q,ao


def state(q,ao):
    return dict(actor=copy.deepcopy(q.state_dict()),actor_opt=copy.deepcopy(ao.state_dict()))


def encode(q,ao,p,updates):
    joint=state(q,ao); buffer=io.BytesIO()
    torch.save(dict(architecture=p['initial_architecture'],joint_state=joint,policy_hash=q.phash(),
        joint_hash=digest(joint),new_RL=updates,Value=0,normal_unchanged=True,
        original_optimizer_not_reused=True,training_score_measure='retained_raw_Gaussian_latents',
        runtime_action='original_clip_then_float32'),buffer)
    raw=buffer.getvalue()
    # Deflate's worst expansion, not its observed compression ratio, admits storage.
    upper=len(raw)+len(raw)//4096+len(raw)//16384+128
    assert upper<=p['model_max_bytes'],(len(raw),upper,p['model_max_bytes'])
    blob=gzip.compress(raw,mtime=0); assert len(blob)<=upper
    return blob,digest(joint),len(raw)


def export(q,ao,p,path,updates):
    blob,joint,raw=encode(q,ao,p,updates)
    with Path(path).open('xb') as f:f.write(blob)
    return dict(path=str(path),sha256=RN.C.sha(path),bytes=len(blob),
        policy_hash=q.phash(),joint_hash=joint,uncompressed_serialized_bytes=raw)


def pack(q,a,row,guard=lambda:None):
    assert row['policy_hash']==q.phash()
    k=int(a['recovery_first']); assert row['seed'] is not None and a['stochastic'][k:].all()
    feats=[]; base=[]; hidden=torch.zeros((1,1,64),dtype=torch.float64)
    with torch.no_grad():
        for i,x in enumerate(a['states']):
            if i%128==0:guard()
            assert np.array_equal(hidden[0,0].numpy(),a['hidden_before'][i])
            n=q.normalized(torch.tensor(x[None])); h,hidden=q.core(q.encoder(n)[None],hidden)
            f=torch.cat([h[0],n],-1)
            b=super(type(q),q).location(h[0],n)
            loc=b+q.replay_head(f)
            assert np.array_equal(loc[0].numpy(),a['locations'][i]),(i,'actual single-row mean')
            if i>=k:feats.append(f);base.append(b)
        assert np.array_equal(hidden[0,0].numpy(),a['last_hidden_after'])
    objective=components(a,row)
    score_count=objective['first_recorded_invalid_suffix_index']
    if score_count is None:score_count=len(feats)
    return dict(id=row['job_id'],features=torch.cat(feats),base=torch.cat(base),score_count=score_count,
        raw=torch.tensor(a['raw_actions'][k:],dtype=torch.float64),
        recorded_location=torch.tensor(a['locations'][k:],dtype=torch.float64),
        objective=objective,source_sha256=row['sha256'],recovery_first=k)


def locations(q,b):
    # Use the deployment's one-row arithmetic, also in all reconstruction roles.
    return torch.cat([b['base'][i:i+1]+q.replay_head(b['features'][i:i+1])
        for i in range(len(b['features']))])


def latent_score(location,raw,sigma):
    sd=location.new_tensor(sigma)
    # raw is retained before clipping/rounding; this is NOT a Gaussian evaluated
    # at an executed clipped endpoint and NOT the stored CAPG tail logp.
    return (-.5*((raw-location)/sd).square()-sd.log()-.5*math.log(2*math.pi)).sum()


def step(q,ao,p,batches,emit=lambda *a:None,round_index=0):
    assert len(batches)==6
    old_fixed=fixed_hash(q); before=digest(state(q,ao)); ao.zero_grad(set_to_none=True)
    loss=torch.zeros((),dtype=torch.float64); pairs=[]
    for key in p['training_ids']:
        peers=[b for b in batches if b['id']==key]; assert len(peers)==2
        scores=[]
        for b in peers:
            loc=locations(q,b)
            assert torch.equal(loc.detach(),b['recorded_location'])
            # Once the declared absorbing unsafe cost is determined at a
            # decision-start observation, later random draws have no downstream
            # cost. Omit only those draws, never the action causing the event.
            end=b['score_count']
            scores.append(latent_score(loc[:end],b['raw'][:end],p['raw_sigma']))
        delta=peers[0]['objective']['return_value']-peers[1]['objective']['return_value']
        loss=loss-delta*(scores[0]-scores[1])/6.
        pairs.append(dict(id=key,return_difference=delta,
            safe_GOAL=sum(b['objective']['safe_GOAL'] for b in peers),
            unsafe=sum(b['objective']['unsafe'] for b in peers)))
    if not any(abs(x['return_difference'])>1e-9 for x in pairs):
        assert digest(state(q,ao))==before
        return dict(state='NO_SIGNAL',Actor=0,Value=0,pairs=pairs,before_joint_hash=before,after_joint_hash=before)
    assert torch.isfinite(loss); loss.backward()
    params=list(q.replay_head.parameters()); assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in params)
    gradient=torch.cat([v.grad.reshape(-1) for v in params]); gradient_hash=digest(gradient)
    norm=float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True))
    assert norm>0
    emit('BEFORE',round_index); ao.step(); emit('AFTER',round_index)
    assert fixed_hash(q)==old_fixed
    return dict(state='UPDATED',Actor=1,Value=0,loss=float(loss.detach()),
        gradient_hash=gradient_hash,unclipped_gradient_norm=norm,pairs=pairs,
        before_joint_hash=before,after_joint_hash=digest(state(q,ao)),policy_hash=q.phash(),
        gradient_measure='raw_latent_Gaussian_score_until_absorbing_cost_is_determined',
        normalization='equal_3_conditions_no_length_or_batch_standardization')
