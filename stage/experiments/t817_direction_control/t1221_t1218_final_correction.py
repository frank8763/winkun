import os,json
from t1178_control import ROOT,start,finish
def audit():
 r=json.loads((ROOT/"stage/runs/t817_direction_control/t1217_history/RESULT.json").read_text())
 i=json.loads((ROOT/"stage/runs/t817_direction_control/t1217_history/INDEPENDENT.json").read_text())
 m=json.loads((ROOT/"stage/runs/t817_direction_control/t1217_history/MAIN.json").read_text())
 a=json.loads((ROOT/"stage/runs/t817_direction_control/t1218_finite_compatibility_gate_audit/RESULT.json").read_text())
 protected=len(r["versus_T1215"]["groups"]["protected825"]["lost"])
 cold_total=len(i["findings"]["groups"]["total"]["lost"])
 main_total=len(m["findings"]["groups"]["total"]["lost"])
 reported=a["findings"]["current_gaps"]["T1217_protected_losses"]
 return {"status":"CORRECTED_NO_GO","source_reported_value":reported,"correct_protected825_lost":protected,"cold_total_group_lost":cold_total,"main_total_group_lost":main_total,"independent_totals_equal":cold_total==main_total,"index_error":reported==cold_total and protected!=reported,"training_authorized":False,"T1218_gate_status_unchanged":a["findings"]["gates"],"no_new_science":True}
if __name__=="__main__":
 role=os.environ["STAGE_ROLE"]; out=start(role); finish(out,role,"CORRECTION_ONLY",findings=audit())
