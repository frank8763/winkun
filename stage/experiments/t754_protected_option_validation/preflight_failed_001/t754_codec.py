"""Prospective exact reference/literal recorder. No policy or simulator calls.

Reference choices are made only AFTER fresh values exist and compare equal.
This module never supplies actions/observations to the native controller.
All data formats bind exact dtype, shape, and bytes, including signed zero.
"""
from pathlib import Path
import hashlib, io, json, zipfile
import numpy as np

VERSION=1


def sha_bytes(b): return hashlib.sha256(b).hexdigest()
def sha_file(p): return sha_bytes(Path(p).read_bytes())


def describe(v):
    a=np.asarray(v); assert a.dtype.kind not in 'OVSU'
    if a.dtype.kind in 'fc': assert np.isfinite(a).all()
    return dict(dtype=a.dtype.str,shape=list(a.shape),bytes_sha256=sha_bytes(a.tobytes(order='C')),nbytes=a.nbytes)


def same(a,b):
    return a.dtype.str==b.dtype.str and a.shape==b.shape and a.tobytes(order='C')==b.tobytes(order='C')


def load_npz(path):
    with np.load(path,allow_pickle=False) as z: a={k:z[k].copy() for k in z.files}
    if 'last_next_state' in a:
        a['next_states']=np.concatenate([a['states'][1:],a.pop('last_next_state')])
    return a


def encode(actual, reference=None):
    """Return lossless archive bytes and the complete typed-value manifest.

    reference is an immutable existing NPZ descriptor {path, sha256}. The
    caller separately enforces format eligibility and real native execution.
    Literal NPY members are ZIP_STORED: no assumed compression ratio.
    """
    assert actual and all(isinstance(k,str) and '/' not in k for k in actual)
    base={}
    if reference is not None:
        assert sha_file(reference['path'])==reference['sha256']
        base=load_npz(reference['path'])
    meta=dict(version=VERSION,reference=reference,order=list(actual),fields={})
    literal={}; known={}
    for index,(key,v) in enumerate(actual.items()):
        v=np.asarray(v); desc=describe(v); method=None
        if key in base and same(v,base[key]):
            method=dict(kind='reference',field=key)
        if method is None:
            for other,prior in known.items():
                if same(v,prior):method=dict(kind='alias',field=other);break
        if method is None and v.size:
            first=np.ascontiguousarray(v).reshape(-1)[:1]
            filled=np.empty(v.shape,dtype=v.dtype);filled[...] = first[0]
            if same(filled,v):method=dict(kind='constant',scalar_bytes=first.tobytes().hex())
        if method is None and key not in ['hidden_before','last_hidden_after'] and 'hidden_before' in actual and 'last_hidden_after' in actual:
            hb=actual['hidden_before'];last=actual['last_hidden_after']
            if hb.ndim==2 and last.shape==hb.shape[1:]:
                shifted=np.concatenate([hb[1:],last[None]],axis=0)
                if same(v,shifted):method=dict(kind='shifted_hidden',before='hidden_before',last='last_hidden_after')
        if method is None and key=='next_states' and 'states' in actual:
            states=actual['states']
            if v.ndim==2 and v.shape==states.shape and len(v)>0 and same(v[:-1],states[1:]):
                member=f'tail_{index:03d}.npy';buf=io.BytesIO();np.save(buf,v[-1:].copy(),allow_pickle=False)
                literal[member]=buf.getvalue();method=dict(kind='shifted_states',states='states',member=member)
        if method is None:
            member=f'literal_{index:03d}.npy';buf=io.BytesIO();np.save(buf,v,allow_pickle=False)
            literal[member]=buf.getvalue();method=dict(kind='literal',member=member)
        meta['fields'][key]=dict(**desc,**method);known[key]=v
    blob=io.BytesIO()
    with zipfile.ZipFile(blob,'w',compression=zipfile.ZIP_STORED) as archive:
        archive.writestr('manifest.json',json.dumps(meta,separators=(',',':'),allow_nan=False).encode())
        for name,data in literal.items():archive.writestr(name,data)
    return blob.getvalue(),meta


def decode(blob, expected_reference=None):
    """Independent reconstruction: only immutable arrays and recorded bytes.

    No model/normalizer/gate/runtime import, forward pass, or native call is
    permitted or needed. Field references are a bounded acyclic graph.
    """
    with zipfile.ZipFile(io.BytesIO(blob),'r') as archive:
        names=archive.namelist();assert len(names)==len(set(names)) and 'manifest.json' in names
        metadata_bytes=archive.read('manifest.json');assert len(metadata_bytes)<=256*2**10
        meta=json.loads(metadata_bytes);assert meta['version']==VERSION
        order=meta['order'];assert len(order)==len(set(order))<=128 and set(order)==set(meta['fields'])
        ref=meta['reference'];base={}
        if ref is not None:
            assert expected_reference is not None and ref==expected_reference,'Wrong/unapproved canonical reference'
            assert sha_file(ref['path'])==ref['sha256'],'Changed canonical reference'
            base=load_npz(ref['path'])
        else:assert expected_reference is None
        out={};visiting=set();used={'manifest.json'}
        def field(key):
            if key in out:return out[key]
            assert key in meta['fields'] and key not in visiting,'Cyclic or missing field reference'
            visiting.add(key);d=meta['fields'][key];dtype=np.dtype(d['dtype']);shape=tuple(d['shape'])
            assert dtype.kind not in 'OVSU' and len(shape)<=4 and all(isinstance(n,int) and 0<=n<=100000 for n in shape)
            elements=1
            for n in shape:elements*=n
            assert elements*dtype.itemsize==d['nbytes']<=16*2**20
            if d['kind']=='reference':v=base[d['field']].copy()
            elif d['kind']=='alias':v=field(d['field']).copy()
            elif d['kind']=='constant':
                raw=bytes.fromhex(d['scalar_bytes']);assert len(raw)==dtype.itemsize
                v=np.empty(shape,dtype=dtype);v[...] = np.frombuffer(raw,dtype=dtype)[0]
            elif d['kind']=='shifted_hidden':
                before=field(d['before']);last=field(d['last'])
                v=np.concatenate([before[1:],last[None]],axis=0)
            elif d['kind']=='shifted_states':
                states=field(d['states']);member=d['member']
                assert member.startswith('tail_') and member.endswith('.npy') and '/' not in member
                raw=archive.read(member);assert len(raw)<=4096+states[0].nbytes
                tail=np.load(io.BytesIO(raw),allow_pickle=False);used.add(member)
                assert tail.shape==(1,*states.shape[1:]) and tail.dtype.str==states.dtype.str
                v=np.concatenate([states[1:],tail],axis=0)
            elif d['kind']=='literal':
                member=d['member'];assert member.startswith('literal_') and member.endswith('.npy') and '/' not in member
                raw=archive.read(member);assert len(raw)<=d['nbytes']+4096
                v=np.load(io.BytesIO(raw),allow_pickle=False);used.add(member)
            else:raise AssertionError('Unknown codec operation')
            assert describe(v)=={k:d[k] for k in ['dtype','shape','bytes_sha256','nbytes']},('Decoded typed bytes mismatch',key)
            visiting.remove(key);out[key]=v;return v
        for key in order:field(key)
        assert set(names)==used,'Unbound extra archive members'
        return {key:out[key] for key in order},meta


def write(path,actual,reference,limit):
    blob,meta=encode(actual,reference)
    assert len(blob)<=limit,'Prospective record exceeded registered bound'
    rebuilt,_=decode(blob,reference)
    assert list(rebuilt)==list(actual) and all(same(rebuilt[k],v) for k,v in actual.items())
    with Path(path).open('xb') as f:f.write(blob)
    return dict(path=str(path),sha256=sha_bytes(blob),bytes=len(blob),fields=meta['fields'],
                all_actual_values_compared_before_reference=True,all_decoded_bytes_compared=True)


def selftest():
    # Synthetic-only fixture; no old model or physics consumed.
    a=dict(hidden_before=np.arange(12,dtype=np.float64).reshape(3,4),
           last_hidden_after=np.asarray([12.,13.,14.,15.],np.float64),
           action=np.asarray([[0.,-0.],[1.,-1.],[.25,-.25]],np.float32),
           mode=np.zeros(3,np.uint8))
    a['same_action']=a['action'].copy()
    a['after']=np.concatenate([a['hidden_before'][1:],a['last_hidden_after'][None]],axis=0)
    a['states']=np.arange(18,dtype=np.float32).reshape(3,6)
    a['next_states']=np.concatenate([a['states'][1:],np.ones((1,6),np.float32)],axis=0)
    blob,meta=encode(a);decoded,_=decode(blob)
    assert all(same(decoded[k],v) for k,v in a.items())
    assert meta['fields']['after']['kind']=='shifted_hidden'
    assert meta['fields']['same_action']['kind']=='alias'
    assert meta['fields']['mode']['kind']=='constant'
    assert meta['fields']['next_states']['kind']=='shifted_states'
    # Corruption at dtype/schema/value digest and graph edges must all reject.
    rejected=0
    for mutation in ['dtype','shape','bytes_sha256','cycle']:
        with zipfile.ZipFile(io.BytesIO(blob)) as z:members={k:z.read(k) for k in z.namelist()}
        bad=json.loads(members['manifest.json'])
        if mutation=='cycle':bad['fields']['same_action']['field']='same_action'
        elif mutation=='dtype':bad['fields']['action']['dtype']='<f8'
        elif mutation=='shape':bad['fields']['action']['shape']=[6,1]
        else:bad['fields']['action']['bytes_sha256']='0'*64
        members['manifest.json']=json.dumps(bad).encode();b=io.BytesIO()
        with zipfile.ZipFile(b,'w') as z:
            for k,v in members.items():z.writestr(k,v)
        try:decode(b.getvalue())
        except (AssertionError,ValueError):rejected+=1
        else:raise AssertionError('Corrupt codec artifact accepted: '+mutation)
    assert rejected==4
    return dict(state='PASS',signed_zero_preserved=True,typed_schema_checked=True,
        alias_constant_shift_roundtrip=True,corrupt_dtype_shape_value_cycle_rejected=4,
        no_policy_or_native_import=True,new_native=0,new_optimizer=0)


if __name__=='__main__':print(json.dumps(selftest()))
