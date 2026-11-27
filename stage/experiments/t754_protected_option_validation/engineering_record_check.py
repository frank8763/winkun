"""Metadata-only post-preparation review; no model/physics/fit repetition."""
from pathlib import Path
import ast, importlib.util, json, os, sys, time
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('t754_engineering_review_controller',HERE/'run.py');C=importlib.util.module_from_spec(s);s.loader.exec_module(C)
sys.path.insert(0,str(HERE));import t754_runtime as R
import t754_native as N


def main():
    start=time.time();bound=C.read(C.DOC/'ENGINEERING_RECORD_BOUND.json');assert start<bound['absolute_stop']
    C.previous()
    for unit in ['stage-t754-preflight-finish.service','stage-t754-fullfield-factory-finish.service']:C.unit_stopped(unit)
    N.Base.G._real_affinity(0,{15});p=C.read(C.OUT/'prepared.json')
    jobs=p['jobs'];job=jobs[0];sample=dict(job_id=job['id'],request=dict(job=job,model=p['models']['latched']['path'],seed=None),fixture=True)
    wire=R.encode_row(sample,p);assert R.decode_row(wire,p)==sample
    bad=json.loads(json.dumps(wire));bad['request']['_job_reference']['sha256']='0'*64
    try:R.decode_row(bad,p)
    except AssertionError:pass
    else:raise AssertionError('Corrupt metadata reference accepted')
    target=C.OUT/'engineering_record_fixture';target.mkdir()
    values=[]
    for index in range(7):
        a=dict(states=R.np.arange(240,dtype=R.np.float32).reshape(2,120),actions=R.np.zeros((2,2),R.np.float32),native_counts=R.np.asarray([100,100],R.np.uint8))
        values.append((dict(job_id='SYNTHETIC_ONLY',index=index),(a,dict(cpu=index+8,synthetic_only=True))))
    R.preserve_parent_batch(target,values,p)
    saved=C.read(target/'parent_batch_failure_records.json');assert len(saved['records'])==7
    for index,(request,(a,row)) in enumerate(values):
        record=R.K.load_npz(target/f'failure_worker_{index}.npz');assert all(R.K.same(a[k],v) for k,v in record.items())
    source=ast.parse((HERE/'t754_actor.py').read_text());extra=set()
    for node in ast.walk(source):
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=='append' and isinstance(node.func.value,ast.Attribute) and node.func.value.attr=='tree_tape':
            extra={keyword.arg for keyword in node.args[0].keywords}
    names=set(p['shared_reference_fields'])|extra
    longest=max(jobs,key=lambda j:len(j['id']));longpath='p'*300
    worst=dict(complete=False,collision=False,success=False,timeout=False,administrative_censor=False,physics_steps=9999999999,
        remaining_m=-1.2345678901234567e300,terminal_contact_count=9999999999,policy_hash='f'*64,physics=9999999999,
        array_digest='f'*64,array_hashes={k:'f'*64 for k in names},integration_sha256='f'*64,pid=9999999999,cpu=14,teacher=False,
        teacher_first=None,actual_unforced=True,job_id=longest['id'],request=dict(job=longest,model=longpath,seed=None,query=False,record_key='9999_exact'),
        seed=None,role='fresh',loaded_model_sha256='f'*64,field_boundary=False,exact=False,full=False,path=longpath,sha256='f'*64,
        reference_path=longpath,record_reference=dict(path=longpath,sha256='f'*64))
    maximum_row=len((json.dumps(R.encode_row(worst,p),separators=(',',':'))+'\n').encode())
    assert maximum_row<=p['metadata_row_upper'],('Metadata row ceiling not proven',maximum_row,p['metadata_row_upper'])
    assert time.time()<bound['absolute_stop']
    C.save(C.DOC/'ENGINEERING_RECORD_PREFLIGHT.json',dict(state='PASS_METADATA_ONLY',new_native=0,new_model_forward=0,new_geometry=0,new_optimizer=0,
        seven_simultaneous_parent_records_preserved=True,metadata_reference_roundtrip_and_corrupt_rejection=True,
        maximum_wire_row_schema_upper=maximum_row,wire_row_cap=p['metadata_row_upper'],synthetic_only_arrays=True,
        original_preparation_and_supplement_failures_preserved=True,seconds=time.time()-start))


if __name__=='__main__':main()
