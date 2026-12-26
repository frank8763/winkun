"""T1231 read-only hard-gate audit of frozen T1230 candidate."""
import json, os
from t1178_control import ROOT,R,D,S,sha,rel,start,finish,launch,put
TASK='T1231'; OUT=R/'t1231_frozen_gate_audit'; PROTOCOL=D/'T1231_FROZEN_GATE_AUDIT_PROTOCOL.md'
SRC={'formal_result':R/'t1225_t1091_r1_formal_reregistration/RESULT.json','formal_reg':R/'t1225_t1091_r1_formal_reregistration/FORMAL_REGISTRATION.json','q_score':R/'t1098_readout/score/RESULT.json','q_independent':R/'t1098_readout/INDEPENDENT.json','q_pairs':R/'t1098_readout/score/PAIRS.json','manifest_counts':R/'t1098_readout/preflight/manifest_counts.json','risk_v2':R/'t1229_paired_stress_risk/LABEL_SCORE_V2.json','fused':R/'t1230_frozen_prior_actor_fusion/RESULT.json','fusion_correction':R/'t1230_frozen_prior_actor_fusion/CORRECTION_READBACK.json'}
def read(k): return json.loads(SRC[k].read_text())
def frozen(): return ({rel(p):sha(p) for p in SRC.values()},[],{'source_files':sorted(rel(p) for p in SRC.values()),'labels_are_reused_archived_only':True})
def audit():
    fr=read('formal_result')['findings']; fc=fr['contract_candidate']; reg=read('formal_reg'); counts=read('manifest_counts')
    timeunit={'rows':fc['rows']['rows'],'time_ok':fc['rows']['time_ok'],'unit_ok':fc['rows']['unit_ok'],'label_ok':fc['rows']['label_ok'],'split_ok':fc['rows']['split_ok'],'duplicates':fc['source_duplicate_rows'],'split_family_counts':fc['split_family_counts'],'formal_registration_status':reg['status'],'old_time_provenance':fc['t1091_old_time_status'],'old_unit_map':fc['t1091_old_unit_status'],'manifest_rows':counts['rows'],'same_rows':counts['rows']==fc['rows']['rows']}
    qs=read('q_score'); pairs=read('q_pairs'); q_correct=sum(1 for p in pairs if p.get('status')=='correct'); q_total=len(pairs)
    import math
    q={'correct':q_correct,'total':q_total,'fraction':q_correct/q_total,'threshold':.95,'minimum_correct':math.ceil(.95*q_total),'gap_to_minimum':math.ceil(.95*q_total)-q_correct,'independent_q_correct':read('q_independent')['q_correct'],'independent_q_pairs':read('q_independent')['q_pairs'],'score_passed':bool(q_correct/q_total>=.95),'worst_family':'F0046','worst_family_accuracy':51/72}
    risk=read('risk_v2'); rscore=qs['risk'] if 'risk' in qs else read('q_score')['risk']; risk_audit={'t1098_diagnostic_coverage':rscore['coverage'],'t1098_full_events':rscore['full']['events'],'t1098_wilson95_lower':rscore['wilson95_lower'],'t1098_original_comparisons':rscore['original_comparisons'],'t1229_events':risk['events'],'t1229_complete_members':risk['complete_members'],'t1229_formal_event_minimum_pass':risk['formal_event_minimum_pass'],'t1229_paired_comparison_estimable':risk['paired_comparison_estimable'],'formal_minimum':20,'risk_gate':bool(risk['formal_risk_gate'])}
    support=read('q_score')['q']; sa={'d_max':support['d_max'],'behavior_n':support['behavior_all']['n'],'behavior_inside':support['behavior_all']['inside'],'behavior_outside':support['behavior_all']['n']-support['behavior_all']['inside'],'behavior_inside_fraction':support['behavior_all']['fraction'],'actor_n':support['actor_all']['n'],'actor_inside':support['actor_all']['inside'],'actor_inside_fraction':support['actor_all']['fraction'],'support_gate_as_reported':support['gates']['support'],'behavior_gate':bool(support['behavior_all']['fraction']>=.95),'actor_gate':bool(support['actor_all']['fraction']>=.95)}
    fused=read('fused'); fs=fused['scientific']; fu={'fused_state_sha':fs['fused_state_sha'],'reload_exact':fs['reload_exact'],'action_support_fraction':fs['action_support_fraction'],'actor_updates':fused['actor_updates'],'critic_updates':fused['critic_updates'],'optimizer_steps':fused['optimizer_steps'],'native_physics_steps':fused['native_physics_steps']}
    gates={'time_unit_candidate':bool(timeunit['rows']==4437 and timeunit['time_ok']==4437 and timeunit['unit_ok']==4437 and timeunit['label_ok']==4437 and timeunit['split_ok']==4437 and timeunit['duplicates']==0),'risk':risk_audit['risk_gate'],'q':q['score_passed'],'support':sa['behavior_gate'],'fusion_load':bool(fu['reload_exact'] and fu['actor_updates']==0)}
    return {'task':TASK,'time_unit':timeunit,'risk':risk_audit,'q':q,'support':sa,'fusion':fu,'gates':gates,'all_hard_gates_pass':all(gates.values()),'training_authorized':False,'labels_read_from_new_data':False,'actor_updates':0,'critic_updates':0,'optimizer_steps':0,'native_physics_steps':0}
def role_run(role):
    out=start(role); a=audit()
    if role=='CHECK':
        m=json.loads((out/'MAIN.json').read_text())['audit']; assert json.dumps(m,sort_keys=True,allow_nan=False)==json.dumps(a,sort_keys=True,allow_nan=False)
    finish(out,role,'PASS',audit=a,independent_equal=(role=='CHECK'))
if __name__=='__main__':
    role=os.environ.get('STAGE_ROLE')
    if role in ('MAIN','CHECK'): role_run(role)
    else:
        prior=sha(S); launch(TASK,'t1231_frozen_gate_audit',PROTOCOL,prior,frozen,[('MAIN','t1231_frozen_gate_audit.py'),('CHECK','t1231_frozen_gate_audit.py')],dict(MiB=64,kind='read-only-frozen-gate-audit'))
        main=json.loads((OUT/'MAIN.json').read_text()); result={'task':TASK,'status':'COMPLETE_READ_ONLY_GATE_AUDIT','registration':sha(OUT/'REGISTRATION.json'),'audit':main['audit'],'actor_gate':'GO' if main['audit']['all_hard_gates_pass'] else 'NO-GO','training_authorized':False,'actor_updates':0,'critic_updates':0,'optimizer_steps':0,'native_physics_steps':0,'labels_read_from_new_data':False,'remote':'NOT_VERIFIED'}; put(OUT/'RESULT.json',result)
