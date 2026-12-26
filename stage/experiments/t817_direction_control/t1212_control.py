import contextlib,fcntl,hashlib,json,os,sys,time,traceback
from pathlib import Path
import numpy as np
from t1178_control import ROOT,D,R,S,sha,rel,put,health,bytes_used,retire
from t1212_train_first_alert import OUT,PROTO,SCRIPT,BASE,LOCKS,source_and_pins,load,decode_done,label_stats,identifiability,risk_for_route
E=Path(__file__).resolve().parent
def lock_all():
 st=contextlib.ExitStack()
 for p in LOCKS:
  f=st.enter_context(p.open('rb'));fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
 return st
def ensure():
    assert os.sched_getaffinity(0)=={14} and sha(S)=='10dfe1ff3083219f856610a4074f1def6e4b6d972d0e792eb920b321e2268759'
    assert sha(R/'t1210b_missing_evidence/REGISTRATION.json')=='88143ec41b0a7b4ec21690cb4a83fb555e3e77b210d5f792f780d31c30ddc337'
    assert sha(R/'t1210b_missing_evidence/CHECK.json')=='9663c2949c524f8ffb6e96a97a6541f48db2981478fb4d864319a5649f478416'
    return source_and_pins()
def main():
 role=os.environ['T1212_ROLE']; assert role in ('COLD','MAIN'); src,pins=ensure(); labels,rows=decode_done(src); view=load(R/'t1210b_missing_evidence/'+('COLD_VIEW.json' if role=='COLD' else 'MAIN_VIEW.json'))
 # Use the existing sealed predictions, while only reading allowlisted DONE summaries.
 pred_route='INDEPENDENT' if role=='COLD' else 'MAIN'
 finding={'role':role,**BASE,**health(),'labels_read_after_seal':True,'input_scope':'T1210B sealed VIEW/CHECK plus allowlisted DONE summaries','label_stats':label_stats(labels,rows),'identifiability':identifiability(src,view,labels),'risk':risk_for_route(src,labels,pred_route),'source_count':len(pins),'source_hashes':{rel(p):sha(p) for p in pins},'prediction_source':rel(R/'t1169_frozen_transfer'/(pred_route+'.json')),'training_authorized':False,'actor_gate':'NO-GO'}
 put(OUT/(role+'.json'),finding)
if __name__=='__main__':main()
