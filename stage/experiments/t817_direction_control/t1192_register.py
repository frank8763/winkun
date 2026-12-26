from t1178_control import *
P=D/'T1192_LONGITUDINAL_FORECAST_PROTOCOL.md'
S0='fc79c7252d34c849f684c2a6b3b012580eb147b696aac0b0b309e72bea661dda'
def freeze():
 assert sha(P)=='47bda442476296fa7618636984b9fbab520ae1d7de9d348a469c866b8c38ffcd'
 parent=R/'t1191_cross_beat_progress'; assert sha(parent/'RECEIPT.sha256')=='c941b40916db874360b01d9a06ee5248f526b6e582aaa350c366214da738f05c'
 pins={}
 for p in [P,parent/'RECEIPT.sha256',parent/'RESULT.json',parent/'REGISTRATION.json',
           R/'t1178_ego/COLD5.npy',R/'t1178_ego/MAIN5.npy',R/'t1181_visible_state/COLD5.npy',
           R/'t1181_visible_state/MAIN5.npy',R/'t1184_wheel_constraint/COLD5.npy',
           R/'t1184_wheel_constraint/MAIN5.npy',R/'t1184_wheel_constraint/COLD5.json',
           R/'t1184_wheel_constraint/MAIN5.json',R/'t1185_wheel_score/INDEPENDENT.json',
           R/'t1185_wheel_score/MAIN.json',R/'t1191_cross_beat_progress/RESULT.json',
           E/'t1192_forecast.py',E/'t1192_independent.py',E/'t1192_main.py',E/'t1192_result.py',
           E/'t1178_control.py',ROOT/'run_stage.sh',
           E.parent/'retention_memory/resource_isolation.py']:
  pins[rel(p)]=sha(p)
 logs=list((C/'physical').glob('slot*/*/ticks.jsonl.gz')); assert len(logs)==572
 for p in logs:pins[rel(p)]=sha(p)
 ids=set()
 for d in [R/'t1191_cross_beat_progress',R/'t1184_wheel_constraint',R/'t1185_wheel_score']:
  for p in d.glob('*.json'):
   try:
    q=load(p)
    if q.get('pid') and q.get('ticks'):ids.add((q['pid'],q['ticks']))
   except:pass
 return pins,ids,dict(parent=rel(parent),read_only_inputs=True,preflight='T1192_FORECAST_WITH_FROZEN_INPUTS',
                       folds='family-hash-mod5',prediction='equal_mean_longitudinal_residual',budget='5 roles x 150s <=128MiB')
if __name__=='__main__':
 launch('T1192','t1192_longitudinal_forecast',P,S0,freeze,
  [['COLD5','t1192_forecast.py'],['MAIN5','t1192_forecast.py'],
   ['INDEPENDENT','t1192_independent.py'],['MAIN','t1192_main.py'],['RESULT','t1192_result.py']],
  dict(MiB=128,physics=0,policy_queries=0,optimizer_steps=0,actor_updates=0,forecast=572*400,
       source_step=500,window=5,arms=572,pairs=858,folds=5,compare=1e-9))
