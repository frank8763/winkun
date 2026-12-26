import os,json
from t1178_control import ROOT,start,finish

def audit():
    t=json.loads((ROOT/'stage/runs/t817_direction_control/t1217_history/RESULT.json').read_text())
    a=json.loads((ROOT/'stage/runs/t817_direction_control/t1218_finite_compatibility_gate_audit/RESULT.json').read_text())
    protected=t['versus_T1215']['protected825']
    total=t['summary']['groups']['total']
    reported=a['findings']['current_gaps']['T1217_protected_losses']
    corrected=len(protected['lost'])
    total_lost=len(total['lost'])
    return {'status':'CORRECTED_NO_GO','source_reported_value':reported,'correct_protected825_lost':corrected,'total_group_lost':total_lost,'index_error':reported==total_lost and corrected!=reported,'training_authorized':False,'T1218_gate_status_unchanged':a['findings']['gates'],'no_new_science':True}
if __name__=='__main__':
    role=os.environ['STAGE_ROLE']; out=start(role); finish(out,role,'CORRECTION_ONLY',findings=audit())
