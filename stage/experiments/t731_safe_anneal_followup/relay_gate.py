"""Require the unchanged full sigma control before one fixed follow-up."""

def decide(results):
    if results.get('state')!='COMPLETE':return 'STOP_RECOVERY_INCOMPLETE'
    arm=results.get('arms',{}).get('sigma_annealing',{})
    if arm.get('complete_all_panels') is not True or arm.get('training_audit')!='PASS':return 'STOP_SIGMA_CONTROL_UNVERIFIED'
    for name,total in [('old403',403),('exposed174',174),('recovery18',18),('prospective24',24)]:
        panel=arm.get('panels',{}).get(name,{})
        if panel.get('verified') is not True or panel.get('audit')!='PASS' or panel.get('state')!='COMPLETE' or panel.get('total')!=total:return 'STOP_SIGMA_CONTROL_UNVERIFIED'
        safe=panel.get('safe');ids=panel.get('success_ids');collisions=panel.get('collision_ids')
        if type(safe) is not int or not 0<=safe<=total or not isinstance(ids,list) or len(set(ids))!=safe or not isinstance(collisions,list):return 'STOP_SIGMA_CONTROL_INVALID_COUNTS'
    return 'ELIGIBLE_FIXED_FOLLOWUP'
