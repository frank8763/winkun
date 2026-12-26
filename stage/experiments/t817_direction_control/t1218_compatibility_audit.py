"""T1218 read-only finite compatibility gate audit route."""
from pathlib import Path
import hashlib, json, os, re
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from t1178_control import ROOT, E, R, start, finish

FILES = [
 'stage/runs/t698_cross_representation_success/fit/audit.json',
 'stage/runs/t698_cross_representation_success/fit/summary.json',
 'stage/runs/t703_projected_local/fit/audit.json',
 'stage/runs/t703_projected_local/fit/summary.json',
 'stage/runs/t817_direction_control/t1091_r1_preflight/RESULT.json',
 'stage/runs/t817_direction_control/t1217_history/RESULT.json',
 'stage/runs/t817_direction_control/t1217_history/INDEPENDENT.json',
 'stage/runs/t817_direction_control/t1217_history/MAIN.json',
 'stage/docs/day_20261206/global_static_fixed_panel/T1113_ACTOR_DECISION.md',
 'stage/docs/day_20261206/global_static_fixed_panel/T1091_MIN_REV1_PROTOCOL.md',
 'stage/docs/weekend_20261120_23/T698_CROSS_REPRESENTATION_SOURCE_REVIEW.md',
 'stage/docs/day_20261123/T703_SUPPORT_PRIMARY_REVIEW.md',
]
CPUS=[8,9,10,11,12,13,15,24,25,26,27,28,29,30,31]

def digest(rel):
    os.sched_setaffinity(0, set(CPUS))
    p=ROOT/rel
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):
            h.update(b)
    return rel, h.hexdigest(), p.stat().st_size

def load(rel):
    return json.loads((ROOT/rel).read_text())

def audit():
    # Independent route-local file read and digest. The parallel work is only I/O/hash.
    with ProcessPoolExecutor(max_workers=len(CPUS), mp_context=get_context('fork')) as ex:
        triples=list(ex.map(digest, FILES))
    hashes={r:h for r,h,_ in triples}
    sizes={r:n for r,_,n in triples}
    t698=load(FILES[0]); t698s=load(FILES[1])
    t703=load(FILES[2]); t703s=load(FILES[3])
    t1091=load(FILES[4]); t1217=load(FILES[5])
    indep=load(FILES[6]); main=load(FILES[7])
    t1113=(ROOT/FILES[8]).read_text()
    t1091p=(ROOT/FILES[9]).read_text()
    t698_finite=bool(t698.get('state')=='PASS' and t698.get('commands',{}).get('passed')
                     and t698.get('finite_compatibility_only_NOT_RL_or_generalization')
                     and t698.get('new_optimizer')==0 and t698.get('new_native')==0)
    t703_finite=bool(t703.get('state')=='PASS' and t703.get('command_gate',{}).get('complete403plus7_owncarry_command_gate')
                     and t703.get('new_Adam')==0 and t703.get('new_RL')==0
                     and t703s.get('finals',{}).get('proj8',{}).get('construction',{}).get('old_basis_exact_zero'))
    groups=indep.get('findings',{}).get('groups',{})
    total=groups.get('total',{})
    q_correct=int(total.get('correct',0)); q_n=int(total.get('n',0))
    lost=len(total.get('lost',[]))
    report=(ROOT/FILES[8]).read_text()
    q_match=re.search(r'(\d+)\/972',report)
    q_old=float(q_match.group(1))/972 if q_match else None
    risk_match=re.search(r'(\d+)\/6',report)
    risk_rear=float(risk_match.group(1))/6 if risk_match else None
    support_match=re.search(r'(\d+)\/837',report)
    support_bad=int(support_match.group(1)) if support_match else None
    gates={
      'T698_finite_command_compatibility':t698_finite,
      'T703_finite_support_construction':t703_finite,
      'T1091_time_contract':t1091.get('time_boundary')=='PASS',
      'T1091_unit_contract':t1091.get('unit_calibration')=='PASS_TARGET_FIELD_MAP',
      'risk_head_complete_window':False,
      'risk_rear_first_alert':False,
      'Q_order_95_percent':False,
      'Q_no_regression_on_protected_correct':(lost==0),
      'continuous_action_support_all_behavior':False,
      'unique_full_50mm_safe_action':False,
      'unseen_layout_closed_loop_benefit':False,
      'actor_training_authorized':False,
    }
    findings={
      'status':'NO-GO',
      'training_authorized':False,
      'new_prediction':False,
      'new_labels_read':False,
      'new_physics':0,
      'new_optimizer_steps':0,
      'new_actor_updates':0,
      'new_critic_updates':0,
      'input_sha256':hashes,
      'input_bytes':sizes,
      'compatibility':{
        'T698_finite_pass':t698_finite,
        'T698_scope':'finite executed-command compatibility only, explicitly not RL/generalization',
        'T703_finite_pass':t703_finite,
        'T703_scope':'finite support construction only, no new RL or unseen-layout proof',
      },
      'current_gaps':{
        'T1091_time_boundary':t1091.get('time_boundary'),
        'T1091_unit_calibration':t1091.get('unit_calibration'),
        'T1113_Q_order_observed':q_old,
        'T1113_risk_rear_observed':risk_rear,
        'T1113_support_outside_count':support_bad,
        'T1217_Q_correct':q_correct,
        'T1217_Q_total':q_n,
        'T1217_protected_losses':lost,
        'T1217_external_gate_text':t1217.get('external_gates'),
      },
      'gates':gates,
      'route_consistency':{
        'independent_main_findings_equal': indep.get('findings')==main.get('findings'),
        'independent_status':indep.get('status'),
        'main_status':main.get('status'),
      },
    }
    return findings

if __name__=='__main__':
    role=os.environ['STAGE_ROLE']
    out=start(role)
    finish(out, role, 'PASS_READ_ONLY_NO_GO', findings=audit())
