"""Engineering component only; no new physics, model, or geometric fit."""
from pathlib import Path
import importlib.util, json, os, time, traceback
ROOT=Path(__file__).resolve().parents[3];HERE=Path(__file__).resolve().parent
DOC=ROOT/'stage/docs/weekend_20261127_29/t754'
s=importlib.util.spec_from_file_location('t754_lossless_record_codec_component',HERE/'t754_codec.py')
K=importlib.util.module_from_spec(s);s.loader.exec_module(K)


def save(name,v):
    (DOC/name).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')


def main():
    start=time.time();auth=json.loads((DOC/'PREPARATION_COMPONENT_AUTHORIZATION.json').read_text())
    assert start<auth['absolute_preparation_stop']
    h=ROOT/'stage/experiments/t753_unexecuted_helper_recovery/run.py'
    sp=importlib.util.spec_from_file_location('t754_all_actual_previous_exit_guard',h)
    W=importlib.util.module_from_spec(sp);sp.loader.exec_module(W);W.old_exit();W.C.stopped()
    W.C.unit_stopped('stage-t753-unexecuted-offline-finalizer.service')
    W.C.previous().M.N.N.G._real_affinity(0,{15});assert os.sched_getaffinity(0)=={15}
    W.C.previous().C.resources()
    synthetic=K.selftest()
    p=json.loads((ROOT/'stage/runs/t753_unexecuted_helper_recovery/protocol.json').read_text())
    row=p['source_rows'][0];reference=dict(path=row['path'],sha256=row['sha256'])
    assert K.sha_file(reference['path'])==reference['sha256']
    a=K.load_npz(reference['path']);n=len(a['states'])
    a['normal_hidden_after']=K.np.concatenate([a['hidden_before'][1:],a['last_hidden_after'][None]],axis=0)
    a['recovery_hidden_before']=a['hidden_before'].copy()
    a['gate_mode']=K.np.zeros(n,K.np.uint8)
    # Opaque new fields must remain literal rather than claimed equivalent.
    a['fresh_witness_fixture']=K.np.arange(n*32,dtype=K.np.uint8).reshape(n,32)
    encoded,meta=K.encode(a,reference);b,_=K.decode(encoded,reference)
    assert list(a)==list(b) and all(K.same(a[k],b[k]) for k in a)
    assert meta['fields']['normal_hidden_after']['kind']=='shifted_hidden'
    assert meta['fields']['recovery_hidden_before']['kind']=='alias'
    rejected=0
    for wrong in [dict(reference,sha256='0'*64),None]:
        try:K.decode(encoded,wrong)
        except AssertionError:rejected+=1
        else:raise AssertionError('Unapproved reference accepted')
    assert rejected==2
    # A changed live value is explicitly stored; no reference substitution.
    changed={k:v.copy() for k,v in a.items()};changed['actions'][0,0]=K.np.nextafter(changed['actions'][0,0],K.np.float32(1.))
    if K.same(changed['actions'],a['actions']):changed['actions'][0,0]=K.np.nextafter(changed['actions'][0,0],K.np.float32(-1.))
    assert not K.same(changed['actions'],a['actions'])
    altered,m=K.encode(changed,reference);restored,_=K.decode(altered,reference)
    assert m['fields']['actions']['kind']=='literal' and K.same(restored['actions'],changed['actions'])
    assert K.sha_file(reference['path'])==reference['sha256']
    assert time.time()<auth['absolute_preparation_stop']
    result=dict(state='PASS_COMPONENT_ONLY',synthetic=synthetic,canonical_source_sha256=reference['sha256'],
        canonical_decisions=n,fixture_bytes=len(encoded),changed_fixture_bytes=len(altered),
        actual_typed_fields=len(a),unapproved_reference_rejected=2,new_opaque_values_literal=True,
        changed_live_action_not_replaced=True,source_unchanged=True,elapsed_seconds=time.time()-start,
        independent_decoder_no_policy_or_native=True,real_live_collection_not_yet_implemented=True,
        no_new_native=True,no_new_model_forward=True,no_new_geometry=True,no_new_optimizer=True,
        complete_budget_NOT_YET_PROVEN=True,NOT_REGISTERED=True)
    save('CODEC_COMPONENT_PREFLIGHT.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':
    try:main()
    except BaseException:
        save('CODEC_COMPONENT_FAILURE.json',dict(error=traceback.format_exc(),epoch=time.time(),originals_preserved=True));raise
