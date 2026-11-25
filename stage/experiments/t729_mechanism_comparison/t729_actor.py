"""Load each frozen checkpoint with its recorded sampling configuration."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'stage/experiments/t703_projected_local'))
import t703_actor as Previous
sys.path.insert(0,str(ROOT/'stage/experiments/t699_matched_value'))
import t699_actor as B
torch,np,digest=Previous.torch,Previous.np,Previous.digest

def __getattr__(name):return getattr(Previous,name)

def frozen(p,path):
    saved=B.Existing.Base.P.checkpoint(path)
    if saved.get('architecture')!=B.ARCH:return Previous.frozen(p,path)
    state=saved['joint_state']['actor']
    configuration=saved.get('actor_configuration',{'raw_sigma':[.2,.2]})
    sigma=configuration['raw_sigma'];assert len(sigma)==2 and all(0<s<=.2 for s in sigma)
    q=B.Actor(dict(p,raw_sigma=list(sigma)),len(state['compat_radii']),state['replay_head.0.weight'].shape[0])
    q.load_state_dict(state);assert q.phash()==saved['policy_hash']
    return q.eval()
