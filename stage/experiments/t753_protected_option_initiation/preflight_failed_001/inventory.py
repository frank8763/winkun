"""Read-only checkpoint/corpus facts; no policy instantiation or nearest-neighbor fit."""
from pathlib import Path
import importlib.util,json,gzip,hashlib,io,time,os,traceback
ROOT=Path(__file__).resolve().parents[3];HERE=Path(__file__).resolve().parent
DOC=ROOT/'stage/docs/weekend_20261127_29/t753'


def read(p):return json.loads(Path(p).read_text())
def save(p,v):
    t=Path(str(p)+'.writing');t.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n');t.replace(p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def protocol(path):
    p=read(path)
    if '_study_data' in p:
        ref=p['_study_data'];assert sha(ref['path'])==ref['sha256'];p.update(read(ref['path']))
    return p
def safe(r):return bool(r['complete'] and r['success'] and not r['collision'] and ('fullfield_start_pose' not in r['request']['job'] or not r.get('field_boundary',False)))


def main():
    start=time.time();auth=read(DOC/'PREPARATION_AUTHORIZATION.json');assert time.time()<auth['absolute_preparation_stop']
    s=importlib.util.spec_from_file_location('t753_inventory_previous_guard',ROOT/'stage/experiments/t752_recovery_retention18/run.py')
    C=importlib.util.module_from_spec(s);s.loader.exec_module(C);C.stopped()
    proof=read(ROOT/'stage/docs/weekend_20261127_29/t752/FINAL_CHECK.json');assert proof['state']=='VERIFIED_COMPLETE_ALL_STOPPED'
    C.M.N.N.G._real_affinity(0,{15});assert os.sched_getaffinity(0)=={15}
    import torch
    torch.set_num_threads(1)
    def forbidden(*a,**k):raise AssertionError('Inventory forbids model/gradient/optimizer/native work')
    torch.Tensor.backward=forbidden;torch.autograd.grad=forbidden;torch.optim.Adam.step=forbidden
    manifest_path=ROOT/'stage/runs/t751_committed_recovery_rl/learn/final_hybrid_model.json'
    manifest=read(manifest_path);states={};files={str(manifest_path):sha(manifest_path)}
    for name in ['normal','recovery']:
        model=manifest[name];assert sha(model['path'])==model['sha256'];files[model['path']]=model['sha256']
        saved=torch.load(io.BytesIO(gzip.decompress(Path(model['path']).read_bytes())),map_location='cpu',weights_only=False)
        states[name]=saved['joint_state']['actor'];assert saved['policy_hash']==model['policy_hash']
    common=set(states['normal'])&set(states['recovery']);different=[];common_bytes=0
    for k in sorted(common):
        a,b=states['normal'][k],states['recovery'][k]
        equal=(a.dtype==b.dtype and a.shape==b.shape and a.detach().numpy().tobytes()==b.detach().numpy().tobytes())
        if not equal:different.append(k)
        else:common_bytes+=a.numel()*a.element_size()
    sizes={n:sum(v.numel()*v.element_size() for v in state.values()) for n,state in states.items()}
    extra={n:sorted(set(v)-common) for n,v in states.items()}
    fact=dict(state='WEIGHT_INVENTORY_ONLY_NO_EXECUTABLE_SHARING_YET',source_models=manifest,
        normal_tensor_bytes=sizes['normal'],recovery_tensor_bytes=sizes['recovery'],
        conservative_current_deployment_bytes=sum(sizes.values()),common_tensor_keys=len(common),
        common_byte_identical_bytes=common_bytes,common_different_keys=different,
        normal_extra_keys=extra['normal'],recovery_extra_keys=extra['recovery'],
        potential_shared_tensor_bytes=sum(sizes.values())-common_bytes,
        proposed_gate_centers_bytes=3*184*8,proposed_gate_radii_bytes=3*4,
        sharing_executable_and_standalone_loader='NOT_IMPLEMENTED_NOT_VERIFIED',
        normalizer_control_configuration_equivalence='NOT_YET_VERIFIED',
        original_models_unchanged=True,new_model_forward=0,new_gradient=0,new_optimizer=0,new_native=0)
    save(DOC/'MODEL_TENSOR_INVENTORY.json',fact)
    old=protocol(ROOT/'stage/runs/t743_coupled_support/protocol.json');required=set(old['required403_ids'])
    assert len(required)==403
    panels=[];indexed={}
    for rootname in ['t743_coupled_support','t744_frozen_layout_transfer']:
        folder=ROOT/'stage/runs'/rootname
        if not folder.exists():continue
        for path in folder.glob('*/cases.jsonl.gz'):
            assert time.time()<auth['absolute_preparation_stop'];C.C.resources()
            rr=[json.loads(x) for x in gzip.decompress(path.read_bytes()).decode().splitlines()]
            selected=[r for r in rr if not r.get('exact') and r.get('policy_hash')==manifest['normal']['policy_hash']]
            if not selected:continue
            audit=path.parent/'audit.json';assert read(audit)['state']=='PASS'
            files[str(path)]=sha(path);files[str(audit)]=sha(audit)
            for row in selected:
                key=(row['job_id'],row.get('array_hashes',{}).get('initial_native_integration'),
                    row.get('array_hashes',{}).get('scene_sha256'),row.get('array_hashes',{}).get('task_goal_xy'))
                indexed.setdefault(key,[]).append(row)
            panels.append(dict(folder=path.parent.name,root=rootname,model_policy_hash=manifest['normal']['policy_hash'],
                fresh_rows=len(selected),safe=sum(safe(r) for r in selected),full_raw_rows=sum(bool(r.get('full')) for r in selected),
                required403_present=sum(r['job_id'] in required for r in selected)))
    oldrows=[v for group in indexed.values() for v in group if v['job_id'] in required]
    present={r['job_id'] for r in oldrows};missing=required-present
    assert not missing, 'Missing old403 normal metadata'
    inventory=dict(state='CANONICAL_METADATA_ONLY_ARRAYS_NOT_READ',panels=panels,
        old403_ids_present=len(present),old403_full_raw_ids=len({r['job_id'] for r in oldrows if r.get('full')}),
        semantic_keys=len(indexed),duplicate_semantic_keys=sum(len(v)>1 for v in indexed.values()),
        required_source_ids=old.get('source_ids',[]),normal_model=manifest['normal'],
        protected_features='NOT_COMPUTED',centers='NOT_COMPUTED',radii='NOT_COMPUTED',
        actual_normalized_carry_identity='NOT_CHECKED',codec='NOT_IMPLEMENTED_NOT_ADMITTED')
    save(DOC/'CORPUS_METADATA_INVENTORY.json',inventory)
    save(DOC/'PREPARATION_INVENTORY_RECEIPT.json',dict(state='COMPLETE',elapsed_seconds=time.time()-start,
        source_files=files,science_upper_once=60,count_within_future_preparation_reservation=True,
        new_model_forward=0,new_gradient=0,new_optimizer=0,closed_form_construction=0,new_native=0,outputs_only_metadata=True))
    print(json.dumps(dict(normal_bytes=sizes['normal'],recovery_bytes=sizes['recovery'],
        common_bytes=common_bytes,different_common=len(different),potential_shared=sum(sizes.values())-common_bytes,
        old403_full_raw_ids=inventory['old403_full_raw_ids'],panels=panels,elapsed=time.time()-start),indent=2),flush=True)


if __name__=='__main__':
    try:main()
    except BaseException:
        save(DOC/'INVENTORY_FAILURE.json',dict(error=traceback.format_exc(),epoch=time.time(),originals_preserved=True));raise
