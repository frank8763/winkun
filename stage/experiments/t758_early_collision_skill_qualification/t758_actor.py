"""Retrospective one-switch diagnostic, never a deployable safety selector."""
from pathlib import Path
import copy,importlib.util,json,sys
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'stage/experiments/t754_protected_option_validation'))
import t754_actor as Parent
np,torch,digest=Parent.np,Parent.torch,Parent.digest
ARCH='T758_fixed_precontact_lead_diagnostic_NOT_DEPLOYMENT'

class Gate:
    def __init__(self,centers,radii,first):
        self.base=Parent.G.Gate(centers,radii,True);self.first=first;self.index=0;self.mode=False
    def update(self,state,feature):
        value=self.base.update(state,feature)
        distance=10.*float(state[48]);predicate=distance>.3 and (distance<=2. or value['tick']-value['last_progress']>=2000)
        if self.index<self.first:assert not predicate and not value['signal'],'Original predicate unexpectedly active before oracle point'
        signal=self.index==self.first
        if signal:assert not predicate and not value['support'],'Expected early collision before original predicate changed'
        self.mode=self.mode or signal;self.index+=1
        value.update(mode=self.mode,signal=signal,entries=int(self.mode))
        return value

class Actor(Parent.Actor):
    def __init__(self,p,manifest):
        assert manifest['architecture']==ARCH and manifest['diagnostic_first']>=0
        self.first=int(manifest['diagnostic_first']);m=copy.deepcopy(manifest);m['architecture']=Parent.ARCH
        super().__init__(p,m)
    def reset_noise(self):
        super().reset_noise();self.gate=Gate(self.centers,self.radii,self.first)
    def phash(self):
        return digest(dict(architecture=ARCH,parent=super().phash(),diagnostic_first=self.first,
            diagnostic='one prespecified decision before original contact minus500native ticks, diagnostic only, own carries, original horizon'))

def frozen(p,path):
    if not str(path).endswith('.json'):return Parent.frozen(p,path)
    manifest=json.loads(Path(path).read_text())
    return Actor(p,manifest) if manifest.get('architecture')==ARCH else Parent.frozen(p,path)
