import os,json
from collections import OrderedDict
from t1178_control import ROOT,start,finish
S='stage/runs/t817_direction_control/t1098_readout/score/RESULT.json'
P='stage/runs/t817_direction_control/t1098_readout/preflight/support_contract.json'
R='stage/runs/t817_direction_control/t1225_t1091_r1_formal_reregistration/RESULT.json'
def audit():
 score=json.loads((ROOT/S).read_text()); sup=json.loads((ROOT/P).read_text()); reg=json.loads((ROOT/R).read_text()); q=score['q']; risk=score['risk']
 pairs=q['pairs']; fam={k:{'correct':v.get('correct'),'n':v.get('n'),'accuracy':v.get('accuracy')} for k,v in pairs.items() if k.startswith('T1097-')}
 low=sorted([(k,v['accuracy'],v['correct'],v['n']) for k,v in fam.items()],key=lambda x:(x[1],x[0]))
 queries=sorted(sup.get('queries',[]),key=lambda x:float(x.get('distance',0)),reverse=True)
 return {'status':'GAP_DECOMPOSED_NO_GO','training_authorized':False,'no_new_science':True,'risk':{'formal_passed':risk.get('passed'),'diagnostic_passed':risk.get('diagnostic_pass'),'reason':risk.get('original_comparisons'),'complete_window_events':risk.get('full',{}).get('events'),'complete_window_n':risk.get('full',{}).get('n'),'coverage':risk.get('coverage'),'wilson95_lower':risk.get('wilson95_lower'),'formal_failed_components':{'paired_original_comparison':risk.get('original_comparisons','').startswith('NOT_ESTIMABLE'),'event_count_lt_minimum':risk.get('full',{}).get('events',0)<20}},'q':{'formal_passed':q.get('passed'),'ranking_gate':q.get('gates',{}).get('ranking'),'all_correct':q.get('pairs',{}).get('all',{}).get('correct'),'all_total':q.get('pairs',{}).get('all',{}).get('n'),'all_accuracy':q.get('pairs',{}).get('all',{}).get('accuracy'),'rmse':q.get('q_rmse'),'low_family_groups':low,'worst_family_groups':low[:5],'different_terminal':q.get('pairs',{}).get('different_terminal'),'same_terminal':q.get('pairs',{}).get('same_terminal')},'support':{'formal_status':q.get('gates',{}).get('support'),'d_max':q.get('d_max'),'behavior_inside':q.get('behavior_all',{}).get('inside'),'behavior_total':q.get('behavior_all',{}).get('n'),'behavior_fraction':q.get('behavior_all',{}).get('fraction'),'behavior_outside':q.get('behavior_all',{}).get('n',0)-q.get('behavior_all',{}).get('inside',0),'preview_outside':sup.get('outside'),'preview_total':len(sup.get('queries',[])),'top_outside_queries':queries[:10]},'reregistration':{'formal_candidate':reg.get('formal_registration',{}).get('all_contracts_pass'),'training_authorized':reg.get('training_authorized')}}
if __name__=='__main__':
 role=os.environ['STAGE_ROLE']; out=start(role); finish(out,role,'GAP_DECOMPOSED_NO_GO',findings=audit())
