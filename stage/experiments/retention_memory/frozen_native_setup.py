"""Frozen evaluation factory, independent of obsolete training dataset manifests.

Retains the existing t477 radial wrapper and t344 factory byte-for-byte.
Only the configuration-loading seam is replaced with a minimal, exact-hashed
runtime contract. No historical data check is reported as performed here.
"""
from pathlib import Path
import copy
import hashlib
import inspect
import json
import types

ROOT=Path(__file__).resolve().parents[3]
DOC=ROOT/'stage/docs/closeout_20261202/cfs_closed_loop'

def install(logic):
    import t477_runtime as wide
    expected=json.loads((DOC/'DEPENDENCY_DIAGNOSIS.json').read_text())['runtime_hashes']
    for path,sha in expected.items():
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==sha,path
    original=wide.native_setup
    def runtime_config(p):
        path=Path(p['source_protocol']);relative=str(path.relative_to(ROOT))
        assert relative in expected and hashlib.sha256(path.read_bytes()).hexdigest()==expected[relative]
        source=json.loads(path.read_text())
        # BASE_SETUP only consumes course_protocol. It reads the original course
        # configuration, which is separately locked above.
        result={'course_protocol':source['course_protocol']}
        assert str(Path(result['course_protocol']).relative_to(ROOT)) in expected
        return result
    namespace=dict(original.__globals__)
    # Function code and all factory closures remain those of the locked t477
    # native setup; replace only E.N.science configuration lookup.
    class Namespace:
        def __init__(self,original,**changed):self.original=original;self.changed=changed
        def __getattr__(self,name):
            return self.changed[name] if name in self.changed else getattr(self.original,name)
    namespace['E']=Namespace(wide.E,N=Namespace(wide.E.N,science=runtime_config))
    replacement=types.FunctionType(original.__code__,namespace,original.__name__,original.__defaults__,original.__closure__)
    assert replacement.__code__ is original.__code__
    import t665_native as N
    assert N.Base.C.CANONICAL_SETUP.__code__ is original.__code__
    N.Base.C.CANONICAL_SETUP=replacement
    return dict(factory_code_unchanged=True,configuration='exact-hashed runtime course only',
                omitted='Unrelated historical training input manifest is not read or validated',
                runtime_hashes=expected,sealed_data_read=False)
