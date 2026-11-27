"""Bounded zero-geometry preflight: metadata, normalization and synthetic gate."""
from pathlib import Path
import importlib.util, gzip, io, json, os, sys, time, traceback
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
spec=importlib.util.spec_from_file_location('t753_preflight_controller',HERE/'run.py')
C=importlib.util.module_from_spec(spec);spec.loader.exec_module(C)
import t753_geometry as G


def rows(path):
    return [json.loads(x) for x in gzip.decompress(Path(path).read_bytes()).decode().splitlines()]


def main():
    start=time.time(); bound=C.read(C.DOC/'PREPARATION_UNEXECUTED_BOUND.json')
    assert start<bound['absolute_preparation_stop']
    old=C.previous()
    for unit in [C.UNIT,'stage-t753-offline-finalizer.service']: C.unit_stopped(unit)
    old.M.N.N.G._real_affinity(0,{15}); assert os.sched_getaffinity(0)=={15}
    assert not (C.OUT/'protocol.json').exists() and not C.OUT.exists()
    C.OUT.mkdir()
    import torch, numpy as np
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    def forbidden(*args,**kwargs): raise AssertionError('Preflight forbids native/model step/gradients/optimizer')
    torch.Tensor.backward=forbidden; torch.autograd.grad=forbidden; torch.optim.Adam.step=forbidden
    contract=G.contract(); source_files={}
    manifest_path=C.ROOT/'stage/runs/t751_committed_recovery_rl/learn/final_hybrid_model.json'
    manifest=C.read(manifest_path); normal=manifest['normal']
    assert G.sha(normal['path'])==normal['sha256']; source_files[str(manifest_path)]=G.sha(manifest_path)
    source_files[normal['path']]=normal['sha256']
    # Original frozen loader is really exercised, but .step/.forward are forbidden.
    raw=C.read(C.ROOT/'stage/runs/t751_committed_recovery_rl/protocol.json')
    raw.update(C.read(raw['_study_data']['path']))
    q=old.A.frozen(dict(raw,raw_sigma=[.05,.05]),normal['path'])
    assert q.phash()==normal['policy_hash']; q.step=forbidden
    state=torch.load(io.BytesIO(gzip.decompress(Path(normal['path']).read_bytes())),map_location='cpu',weights_only=False)['joint_state']['actor']
    mean=state['mean'].numpy().copy(); scale=state['scale'].numpy().copy()
    hashes=dict(mean=G.typed_hash(mean),scale=G.typed_hash(scale))
    ids=raw['training_ids']; assert len(ids)==3
    centers_folder=C.ROOT/'stage/runs/t749_terminal_option_contract/approach4'
    assert C.read(centers_folder/'audit.json')['state']=='PASS'
    center_rows=[r for r in rows(centers_folder/'cases.jsonl.gz') if not r.get('exact') and r['job_id'] in ids]
    center_rows=sorted(center_rows,key=lambda r:ids.index(r['job_id'])); assert [r['job_id'] for r in center_rows]==ids
    for name in ['audit.json','summary.json','cases.jsonl.gz']: source_files[str(centers_folder/name)]=G.sha(centers_folder/name)
    source_rows=[]; seen=set(); protected_count=0; fixture=None
    panels=[('t743_coupled_support','candidate_old410'),('t743_coupled_support','candidate_new174'),
            ('t743_coupled_support','candidate_other24'),('t744_frozen_layout_transfer','candidate_layout72')]
    for root,folder in panels:
        base=C.ROOT/'stage/runs'/root/folder; assert C.read(base/'audit.json')['state']=='PASS'
        for name in ['audit.json','summary.json','cases.jsonl.gz']: source_files[str(base/name)]=G.sha(base/name)
        for r in rows(base/'cases.jsonl.gz'):
            if r.get('exact') or r['policy_hash']!=normal['policy_hash']: continue
            assert r['complete'] and r['full'] and not r['administrative_censor']
            key=[r['job_id'],r['array_hashes']['initial_native_integration'],r['array_hashes']['scene_sha256'],r['array_hashes']['task_goal_xy']]
            encoded=json.dumps(key); assert encoded not in seen; seen.add(encoded)
            protected=bool(r['success'] and not r['collision'] and ('fullfield_start_pose' not in r['request']['job'] or not r.get('field_boundary',False)))
            protected_count+=protected
            row={key:r[key] for key in ['job_id','path','sha256','physics']}
            row.update(protected=protected,physical_key=key,source_audit_sha256=G.sha(base/'audit.json'))
            source_rows.append(row); source_files[r['path']]=r['sha256']
            if fixture is None: fixture=row
    assert len(source_rows)==680 and protected_count==529
    center_rows=[{k:r[k] for k in ['job_id','path','sha256','physics']} for r in center_rows]
    source_files.update({r['path']:r['sha256'] for r in center_rows})
    # A real complete payload validates array loader and normalized120 operation,
    # without producing any real centers, distance, radius, or gate decisions.
    a=G.arrays(fixture)
    expected=q.normalized(torch.tensor(a['states'])).detach().numpy()
    normalized=np.clip((a['states'].astype(np.float64)-mean)/scale,-10.,10.)
    assert expected.dtype==normalized.dtype and expected.tobytes()==normalized.tobytes()
    assert G.features(a,mean,scale).shape==(len(a['states']),184)
    wrong=dict(fixture,sha256='0'*64)
    try: G.arrays(wrong)
    except AssertionError: pass
    else: raise AssertionError('Corrupt source accepted')
    assert q.phash()==normal['policy_hash']
    assert time.time()<bound['absolute_preparation_stop']
    budget=C.read(C.DOC/'BUDGET_PROPOSAL.json')
    outside=C.used(C.ROOT/'stage/runs')-C.used(C.OUT)
    auth=C.read(C.DOC/'AUTHORIZATION.json'); assert outside+auth['max_bytes']+auth['margin_bytes']<auth['admission_bytes']
    p=dict(source_rows=source_rows,center_rows=center_rows,normal_model=normal,normalizer_hashes=hashes,source_files=source_files)
    C.save(C.OUT/'prepared.json',p)
    C.save(C.DOC/'PREFLIGHT.json',dict(state='PASS',synthetic_contract=contract,metadata_cases=680,protected_cases=529,
        true_frozen_normal_loader=True,normalizer_bitwise_complete_fixture=True,source_corruption_rejected=True,
        real_geometry_constructed=False,new_native=0,model_forward=0,Actor=0,Value=0,optimizer=0,
        actual_seconds=time.time()-start,preparation_upper_once=600,includes_prior_inventory_upper60=True,
        full_prior_carry_audits_reused_not_network_replayed=True,outside_bytes=outside,max_bytes=auth['max_bytes']))
    print('T753_ZERO_CONSTRUCTION_PREFLIGHT_PASS',time.time()-start,flush=True)


if __name__=='__main__':
    try: main()
    except BaseException:
        C.save(C.DOC/'PREPARATION_FAILURE.json',dict(error=traceback.format_exc(),epoch=time.time(),originals_preserved=True));raise
