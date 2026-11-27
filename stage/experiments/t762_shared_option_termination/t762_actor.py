"""Same frozen pack, explicitly hashed instantaneous termination override."""
from pathlib import Path
import sys,json,hashlib
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'stage/experiments/t760_exact_shared_backbone'))
import t760_actor as Shared
np,torch,digest=Shared.np,Shared.torch,Shared.digest
Base,Parent=Shared.Base,Shared.Parent
ARCH='T762_T760_SHARED_INSTANTANEOUS_TERMINATION_OVERRIDE'

class Actor(Shared.Actor):
    def __init__(self,value):
        super().__init__(value)
        self.manifest=dict(architecture=ARCH,integration='instantaneous')
        self.reset_noise()
        assert not self.gate.latched
    def phash(self):
        return digest(dict(architecture=ARCH,unmodified_latched_parent=Shared.Actor.phash(self),
            termination='instantaneous_eligibility_mask',unique_tensor_bytes=self.actual_unique_tensor_bytes()))

def frozen(p,path):
    manifest=json.loads(Path(path).read_text());assert manifest['architecture']==ARCH and manifest['integration']=='instantaneous'
    ref=manifest['base_pack'];assert ref==p['immutable_base_pack']
    blob=Path(ref['path']).read_bytes();assert hashlib.sha256(blob).hexdigest()==ref['sha256']
    value=Shared.unpack(blob)
    for k in Shared.CONFIG:assert p[k]==value['configuration'][k]
    q=Actor(value);assert q.phash()==manifest['policy_hash']
    assert Shared.Actor.phash(q)==ref['policy_hash']
    return q
