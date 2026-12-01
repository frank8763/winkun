"""Complete live-Session envelope; persist evidence before checking its validity."""
import hashlib
import io
import json
import os
import numpy as np

SCHEMA = 'T792_SESSION_FULL_V1'
SLOT = 640 * 1024
JSON_MAX = 64 * 1024
ROW_NAMES = ('states','actions','native_counts','next_states','poses','next_poses','end_flags','rewards')


def json_array(value):
    def primitive(x):
        if isinstance(x,np.generic):return x.item()
        if isinstance(x,np.ndarray):return x.tolist()
        raise TypeError(type(x).__name__)
    return np.frombuffer(json.dumps(value,sort_keys=True,separators=(',',':'),
                         allow_nan=False,default=primitive).encode(),dtype=np.uint8).copy()


def json_value(array):
    return json.loads(array.tobytes().decode())


def capture(session, *, task, seed, policy, max_abs_xy, origin='LIVE_NATIVE', error=None):
    """Read every arrays() field and the live metadata owned by Session itself.

    No field assertion occurs here. If arrays()/result() fails, preserve all
    accessible rows and metadata, along with the capture error, for diagnosis.
    """
    errors=[]
    try:
        arrays=session.arrays()
    except Exception as exc:
        errors.append(dict(field='arrays',type=type(exc).__name__,message=str(exc)))
        arrays={k:np.asarray([row[i] for row in session.rows]) for i,k in enumerate(ROW_NAMES)}
        for source,target in [('hb','hidden_before'),('ha','hidden_after_partial')]:
            arrays[target]=np.asarray(getattr(session,source,[]))
        proposal=getattr(session,'proposal',[])
        if proposal:
            arrays.update({k:np.asarray([r[k] for r in proposal]) for k in proposal[0]})
    result={}
    try:result=session.result()
    except Exception as exc:
        errors.append(dict(field='result',type=type(exc).__name__,message=str(exc)))
    out={}
    for key,value in arrays.items():
        a=np.asarray(value)
        if a.dtype.hasobject:
            errors.append(dict(field=key,type='ObjectDtype',message='Unsafe non-numeric array rejected'))
        else:out[key]=a.copy()
    extras=dict(ownership=np.asarray(session.owner,dtype=np.uint8),
        hold_sha256=np.asarray(session.digests,dtype=np.uint8).reshape(-1,32),
        task_goal_xy=np.asarray(session.goal,dtype=np.float64),
        scene_sha256=np.frombuffer(bytes.fromhex(session.scene),dtype=np.uint8),
        initial_native_integration=np.asarray(session.initial),
        steps_charged=np.asarray(session.steps,dtype=np.int64),
        step_cap=np.asarray(getattr(session,'cap',23334),dtype=np.int64),
        terminal_json=json_array(result),capture_errors=json_array(errors),
        max_abs_xy=np.asarray(max_abs_xy,dtype=np.float64),
        task=np.asarray(task),seed=np.asarray(seed,dtype=np.int64),policy=np.asarray(policy),
        record_schema=np.asarray(SCHEMA),record_origin=np.asarray(origin),
        sigma=np.asarray([.05,.05],dtype=np.float64),
        producer_error=json_array(None if error is None else dict(type=type(error).__name__,message=str(error))))
    for key,value in extras.items():
        if key in out:
            a=np.asarray(value)
            if out[key].shape!=a.shape or out[key].dtype!=a.dtype or out[key].tobytes()!=a.tobytes():
                errors.append(dict(field=key,type='MetadataDisagreement',message='arrays/live attribute differ'))
        out[key]=np.asarray(value).copy()
    out['capture_errors']=json_array(errors)
    out['session_array_keys']=np.asarray(sorted(arrays),dtype='U40')
    # Preserve compatibility with the frozen scientific loop. These aliases do
    # not replace or discard any real Session array or live terminal metadata.
    for old,new in [('raw','raw_actions'),('location','locations'),('flags','end_flags'),
                    ('counts','native_counts'),('initial','initial_native_integration'),
                    ('final','final_native_integration'),('goal','task_goal_xy')]:
        if new in out:out[old]=out[new].copy()
    if 'next_poses' in out and len(out['next_poses']):out['last_pose']=out['next_poses'][-1].copy()
    out['scene']=np.asarray(session.scene)
    return out


def encode(record):
    buffer=io.BytesIO()
    np.savez(buffer,**record)
    return buffer.getvalue()


def persist(path,record,limit=SLOT):
    """Write the complete, pickle-free NPZ before semantic validation."""
    blob=encode(record)
    assert len(blob)<=limit,('record byte admission',len(blob),limit)
    with path.open('xb') as file:
        file.write(blob)
        file.flush()
        try:descriptor=file.fileno()
        except (AttributeError,io.UnsupportedOperation):descriptor=None
        if descriptor is not None:os.fsync(descriptor)
    return dict(bytes=len(blob),sha256=hashlib.sha256(blob).hexdigest())


def check_capture(record):
    assert record['record_schema'].item()==SCHEMA
    assert json_value(record['capture_errors'])==[],json_value(record['capture_errors'])
    assert record['terminal_json'].nbytes<=JSON_MAX,'Terminal metadata admission'
    assert json_value(record['terminal_json'])['complete'] is True
