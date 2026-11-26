from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'stage/experiments/t703_projected_local'))
import t703_actor as Previous
import native_actor as Native
torch,np,digest=Previous.torch,Previous.np,Previous.digest

def __getattr__(name):return getattr(Previous,name)
def frozen(p,path):
    item=Native.checkpoint(path)
    return Native.frozen(p,path) if item.get('architecture')==Native.ARCH else Previous.frozen(p,path)
