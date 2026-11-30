"""One shared affine fit, exact retention and causal-prefix gate qualification."""
import argparse
import fcntl
import gzip
import hashlib
import io
import os
import resource
import time
import traceback

import t781_common as C
import t779_model as M

np, torch, A = M.np, M.torch, M.A


def project(features, q):
    return A.project(features, q.projection)


def nearest(queries, protection, block):
    best = torch.full((len(queries),), float('inf'), dtype=torch.float64)
    witness = torch.full((len(queries),), -1, dtype=torch.int64)
    for qs in range(0, len(queries), block):
        qe = min(qs + block, len(queries))
        local = torch.full((qe-qs,), float('inf'), dtype=torch.float64)
        local_witness = torch.full((qe-qs,), -1, dtype=torch.int64)
        for ps in range(0, len(protection), block):
            C.guard()
            d = ((queries[qs:qe,None] - protection[None,ps:ps+block])**2).sum(-1)
            value, index = d.min(-1)
            better = value < local
            local[better], local_witness[better] = value[better], index[better] + ps
        best[qs:qe], witness[qs:qe] = local.sqrt(), local_witness
    return best, witness


def kernel(squared_distance, radius):
    positive = radius > 0
    safe = torch.where(positive, radius, torch.ones_like(radius))
    value = (1-squared_distance/safe.square()).clamp(min=0).square()
    return torch.where(positive, value, torch.zeros_like(value))


def apply(reference, feature, weights, gate):
    if gate == 0.:
        return reference
    residual = (gate*(feature@weights[:-1]+weights[-1]))[0].clamp(-.15,.15).numpy()
    return np.clip(reference.astype(np.float64)+residual,-1.,1.).astype(np.float32) if residual.any() else reference


class Gates:
    def __init__(self, q, frozen, data, protection, block):
        self.q, self.frozen, self.data = q, frozen, data
        self.protection, self.block = protection, block
        self.keys = {tuple(row) for row in protection.numpy()}

    def values(self, feature):
        started = time.perf_counter_ns()
        z = project(feature,self.q)
        d2 = (self.data['centers']-z).square().sum(-1)
        radial = float(kernel(d2,self.data['radii']).max())
        radial_end = time.perf_counter_ns()
        if tuple(z[0].tolist()) in self.keys:
            distance, witness = 0., -1
        else:
            d, i = nearest(z,self.protection,self.block)
            distance, witness = float(d[0]), int(i[0])
        extra = kernel(d2,self.data['spacing'])*kernel(d2,torch.tensor(distance,dtype=torch.float64))
        joint = max(radial,float(extra.max()))
        self.radial_ns = radial_end-started
        self.extension_ns = time.perf_counter_ns()-radial_end
        return radial, joint, distance, witness, int(torch.argmin(d2)), float(d2.min().sqrt())

    def command(self, base, feature):
        started = time.perf_counter_ns()
        reference = self.frozen.command(base,feature)[0]
        parent_ns = time.perf_counter_ns()-started
        geometry = self.values(feature)
        radial, joint = geometry[:2]
        started = time.perf_counter_ns()
        r = apply(reference,feature,self.data['weights'],radial)
        radial_apply_ns = time.perf_counter_ns()-started
        started = time.perf_counter_ns()
        j = apply(reference,feature,self.data['weights'],joint)
        self.last_latency_ns = (parent_ns+self.radial_ns+radial_apply_ns,
            parent_ns+self.radial_ns+self.extension_ns+time.perf_counter_ns()-started)
        return reference, r, j, geometry


def replay(q, path):
    data = M.read_npz(path)
    features, bases = M.trace(q,data,data.get('base_command',data['actions']),C.guard)
    return data, features, bases


def construct(p,q,frozen,block,reuse=False):
    demo, features, bases = replay(q,C.ROOT/'stage/runs/t779_aprime_feedback/attempt_02.npz')
    duplicate = M.read_npz(C.ROOT/'stage/runs/t779_aprime_feedback/attempt_03.npz')
    assert len(features) == 390 and demo['end_flags'][-1].tolist() == [0,1,0]
    assert M.digest(demo) == M.digest(duplicate)
    reference = np.stack([frozen.command(b,f[None])[0] for f,b in zip(features,bases,strict=True)])
    labels = demo['actions'].astype(np.float64)-reference
    active = np.any(labels != 0,axis=-1)
    assert not active[0] and active.any()
    with gzip.open(C.CACHE,'rb') as file:
        cached = torch.load(io.BytesIO(file.read()),map_location='cpu',weights_only=False)
    old = cached['x']
    assert old.shape == (83693,184)
    recent, fr, br = replay(q,p['protected_successes'][0]['path'])
    recent2 = M.read_npz(p['protected_successes'][1]['path'])
    assert all(np.array_equal(recent[k],recent2[k]) for k in ('states','actions','base_command'))
    anchored, fa, ba = replay(q,p['prior_A_success']['path'])
    anchor2 = M.read_npz(p['prior_B_success']['path'])
    assert all(np.array_equal(anchored[k],anchor2[k]) for k in ('states','actions','base_command','residual'))
    development, fd, bd = replay(q,C.ROOT/'stage/runs/t779_aprime_feedback/attempt_00.npz')
    protected = torch.cat([old,fr,fa[:1],fa,fd[:1]])
    assert len(protected) == 84451 and len(fr)==376 and len(fa)==380
    projection = torch.cat([project(protected[i:i+block],q) for i in range(0,len(protected),block)])
    centers = project(features[active],q)
    distance, witness = nearest(centers,projection,block)
    assert torch.gt(distance,0).all(), ('nonzero-label protection conflict',torch.where(distance==0)[0].tolist())
    gaps = (centers[:,None]-centers[None]).square().sum(-1)
    gaps[gaps==0] = float('inf')
    spacing = gaps.amin(-1).sqrt()
    assert torch.isfinite(spacing).all()
    radii = .49*distance
    d2 = (centers[:,None]-centers[None]).square().sum(-1)
    assert torch.equal(kernel(d2,radii[None]).amax(-1),torch.ones(len(centers),dtype=torch.float64))
    assert torch.equal((kernel(d2,spacing[None])*kernel(d2,distance[:,None])).amax(-1),torch.ones(len(centers),dtype=torch.float64))
    design = torch.cat([features[active],torch.ones((int(active.sum()),1),dtype=torch.float64)],dim=-1)
    cutoff = max(design.shape)*torch.finfo(torch.float64).eps
    if reuse:
        arrays = M.read_npz(C.OUT/'candidate.npz')
        weights = torch.from_numpy(arrays['weights'])
        rank = C.read(C.OUT/'audit.json')['report']['fit']['rank']
    else:
        fit = torch.linalg.lstsq(design,torch.from_numpy(labels[active]),rcond=cutoff,driver='gelsd')
        weights, rank = fit.solution, int(fit.rank)
    assert torch.isfinite(weights).all()
    data = dict(centers=centers,radii=radii,spacing=spacing,weights=weights)
    model = Gates(q,frozen,data,projection,block)
    for start in range(0,len(projection),block):
        C.guard()
        distances = (projection[start:start+block,None]-centers[None]).square().sum(-1)
        assert not kernel(distances,radii[None]).any(), ('radial protection failed',start)
    fit_report = dict(decisions=len(features),nonzero_label_centers=len(centers),rank=rank,
        rank_cutoff=cutoff,min_protected_distance=float(distance.min()),weights_sha=M.digest(weights.numpy()),
        geometry_sha=M.digest({k:v.numpy() for k,v in data.items()}))
    context = dict(cached=cached,protected=protected,recents=[(recent,fr,br),(anchored,fa[:1],ba[:1]),
        (anchored,fa,ba),(development,fd[:1],bd[:1])],demo=demo,fit_features=features,
        development=(development,fd,bd))
    return model, fit_report, context


def retained(p,q,model,ctx):
    load = A.Old.Existing.L.T.R.E.N.S.arrays
    seen, histories = 0, 0
    stream = hashlib.sha256()
    def check(base,feature,expected):
        nonlocal seen
        reference, radial, joint, geo = model.command(base,feature)
        assert geo[0]==geo[1]==geo[2]==0., ('protection gate',seen,geo)
        assert M.same_command(reference,expected) and M.same_command(radial,expected) and M.same_command(joint,expected), ('protection command',seen)
        stream.update(np.asarray(joint,np.float32).tobytes())
        seen += 1
    for entries in (p['protected403_rows'],p['novel_rows']):
        for row in entries:
            C.guard()
            data = load(row['path'])
            q.reset_noise()
            hidden = None
            for i,state in enumerate(data['states']):
                if i:
                    assert M.same_command(state[117:119],data['actions'][i-1])
                before = np.zeros(64) if hidden is None else hidden[0,0].numpy()
                assert np.array_equal(before,data['hidden_before'][i]), (row['id'],i,'carry')
                x = torch.from_numpy(state[None])
                command,_,hidden,_ = q.step(x,hidden)
                feature = M.input_feature(q,x,hidden)
                assert torch.equal(feature[0],ctx['cached']['x'][seen]), ('cache feature',seen)
                check(command[0].numpy().astype(np.float32),feature,data['actions'][i])
            assert np.array_equal(hidden[0,0].numpy(),data['last_hidden_after'])
            histories += 1
    assert seen == 83693 and histories == 410
    for data, features, bases in ctx['recents']:
        for i,(feature,base) in enumerate(zip(features,bases,strict=True)):
            check(base,feature[None],data['actions'][i])
    assert seen == 84451
    example = np.array([-0.,.125],np.float32)
    assert M.same_command(apply(example,ctx['protected'][:1],model.data['weights'],0.),example)
    return dict(passed=True,rows=seen,histories=histories,carry_exact=True,gate_exact_zero=True,
        command_bits_exact=True,signed_zero_checked=True,commands_sha256=stream.hexdigest())


def query_report(model, ctx, data, features, bases, distinct):
    z = project(features, model.q)
    centers = model.data['centers']
    center_distances = (z[:,None] - centers[None]).square().sum(-1)
    radial = kernel(center_distances, model.data['radii'][None]).amax(-1)
    distance, nearest_row = nearest(z, model.protection, model.block)
    extra = kernel(center_distances, model.data['spacing'][None]) * kernel(center_distances, distance[:,None])
    joint = extra.amax(-1).maximum(radial)
    weights = model.data['weights']
    reference = np.stack([model.frozen.command(base,feature[None])[0] for feature,base in zip(features,bases,strict=True)])
    def commanded(gate):
        return np.stack([apply(ref,feature[None],weights,float(g)) for ref,feature,g in zip(reference,features,gate,strict=True)])
    radial_commands, joint_commands = commanded(radial), commanded(joint)
    same = lambda x: (x.view(np.uint32)==data['actions'].view(np.uint32)).all(-1)
    equal = same(reference) & same(radial_commands) & same(joint_commands)
    indices = np.flatnonzero(~equal)
    first = int(indices[0]) if len(indices) else None
    eligible, witness = False, None
    if first is not None:
        i = first
        raw = np.concatenate([ctx['demo']['states'],ctx['development'][0]['states']])
        fields = np.r_[0:117,119:120]
        d = np.max(np.abs(raw[:,fields].astype(np.float64)-data['states'][i,fields]),axis=-1)
        fitted = torch.cat([ctx['fit_features'],ctx['development'][1]])
        different_features = not bool(torch.eq(fitted,features[i]).all(-1).any())
        different_reset = not np.array_equal(data['states'][0,fields],ctx['demo']['states'][0,fields])
        eligible = bool(distinct and different_reset and np.all(d>0) and different_features and
            M.same_command(reference[i],data['actions'][i]) and M.same_command(radial_commands[i],reference[i]) and np.any(joint_commands[i]!=reference[i]))
        obs_index = int(d.argmin())
        witness = dict(decision=i+1,prior_physics=int(data['native_counts'][:i].sum()),reference=reference[i].tolist(),radial=radial_commands[i].tolist(),query=joint_commands[i].tolist(),actual_delta=(joint_commands[i].astype(np.float64)-reference[i]).tolist(),geometry=[float(radial[i]),float(joint[i]),float(distance[i]),int(nearest_row[i])],different_reset=different_reset,current_observation_distinct=bool(np.all(d>0)),joint_feature_distinct=different_features,nearest_observation_maxabs=float(d[obs_index]),nearest_observation_differing_fields=np.flatnonzero(raw[obs_index]!=data['states'][i]).tolist(),observation_sha=M.digest(data['states'][i]),carry_sha=M.digest(features[i,:64].numpy()))
    report = dict(decisions=len(features),common_prefix_decisions=first if first is not None else len(features),qualifies_new_history=eligible,first_divergence=witness,radial_changes=int(np.any(radial_commands!=reference,axis=-1).sum()),query_changes=int(np.any(joint_commands!=reference,axis=-1).sum()),query_open=int((joint>0).sum()),radial_open=int((radial>0).sum()),output_digest=M.digest(dict(reference=reference,radial=radial_commands,query=joint_commands,geometry=np.stack([radial,joint,distance],axis=1))))
    samples=[]
    probe_indices=sorted(set([0,len(features)-1]+([first] if first is not None else [])))
    for i in probe_indices:
        C.guard()
        ref,r,j,g=model.command(bases[i],features[i:i+1])
        assert M.same_command(ref,reference[i]) and M.same_command(r,radial_commands[i]) and M.same_command(j,joint_commands[i]), ('one-row execution mismatch',i)
        assert g[0]==float(radial[i]) and g[1]==float(joint[i]) and g[2]==float(distance[i]),('one-row geometry mismatch',i)
        samples.append(model.last_latency_ns)
    measured=np.asarray(samples,np.float64)/1e6
    return report,dict(probe_indices=probe_indices,radial_median_ms=float(np.median(measured[:,0])),query_median_ms=float(np.median(measured[:,1])),query_max_ms=float(measured[:,1].max()),one_row_probes_exact=True)


def run(mode):
    start = time.monotonic()
    branch = C.OUT/mode
    branch.mkdir(parents=True, exist_ok=True)
    p = C.protocol()
    block = 193 if mode=='audit' else 256
    q = M.base_actor(p)
    frozen = M.Parent.Control(q,M.Parent.locked_delta(p),None,'student')
    model,fit,ctx = construct(p,q,frozen,block,reuse=False)
    assert fit==C.read(C.ROOT/'stage/runs/t780_query_dependent_preflight/main_partial.json')['fit'], 'T780 fitted function changed'
    print('Fit ready',fit,flush=True)
    keep = retained(p,q,model,ctx)
    C.save(branch/'retention.json',keep)
    print('Retention passed',keep,flush=True)
    queries,latency = {},{}
    for number in p['locked_queries']:
        data,features,bases = replay(q,C.ROOT/f'stage/runs/t769_overlap_support_native/record_{number:03d}_candidate.npz')
        queries[str(number)],latency[str(number)] = query_report(model,ctx,data,features,bases,True)
        C.save(branch/f'query_{number}.json',dict(report=queries[str(number)],latency=latency[str(number)]))
    data,features,bases = ctx['development']
    queries['A_prime'],latency['A_prime'] = query_report(model,ctx,data,features,bases,False)
    report = dict(retention=keep,fit=fit,queries=queries,distinct_history_gate=any(queries[str(n)]['qualifies_new_history'] for n in p['locked_queries']),
        physics_added=0,native_commands_added=0,optimizer_updates=0,backward_calls=0)
    report['both_gates_pass'] = keep['passed'] and report['distinct_history_gate']
    with (branch/'candidate.npz').open('wb') as file:
        np.savez_compressed(file,**{k:v.numpy() for k,v in model.data.items()})
    C.save(branch/f'{mode}.json',dict(state='COMPLETE',report=report,latency_full_command=latency,
        internal_elapsed_s=time.monotonic()-start,max_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        chunk_size=block))
    print('Complete',report,flush=True)


def entry():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=('main','audit'))
    mode = parser.parse_args().mode
    os.sched_setaffinity(0,{8 if mode=='main' else 9})
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    assert not torch.cuda.is_initialized()
    C.OUT.mkdir(exist_ok=True)
    try:
        C.guard(); C.resources_and_space(); C.verify_inputs()
        with torch.no_grad():
            run(mode)
        C.guard(); C.resources_and_space(); C.verify_inputs()
    except BaseException:
        C.save(C.OUT/f'{mode}_failure.json',dict(error=traceback.format_exc(),epoch=time.time()))
        raise


if __name__=='__main__':
    entry()
