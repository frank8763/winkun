"""Pure metadata conditions for the single permitted follow-up."""

def decide(results):
    if results.get('state')!='COMPLETE' or results.get('complete_all_arms') is not True:
        return 'STOP_PREDECESSOR_INCOMPLETE'
    arms=results.get('arms',{})
    for name in ['safe_terminal_target','sigma_annealing']:
        arm=arms.get(name,{})
        if arm.get('complete_all_panels') is not True or arm.get('training_audit')!='PASS':
            return 'STOP_PREDECESSOR_UNVERIFIED'
        panels=arm.get('panels',{})
        for panel_name,total in [('old403',403),('exposed174',174),('recovery18',18),('prospective24',24)]:
            panel=panels.get(panel_name,{})
            if panel.get('verified') is not True or panel.get('state')!='COMPLETE' or panel.get('audit')!='PASS' or panel.get('total')!=total:
                return 'STOP_PREDECESSOR_UNVERIFIED'
            safe=panel.get('safe');ids=panel.get('success_ids');collisions=panel.get('collision_ids')
            if type(safe) is not int or not 0<=safe<=total or not isinstance(ids,list) or len(set(ids))!=safe or not isinstance(collisions,list):
                return 'STOP_PREDECESSOR_INVALID_COUNTS'
        practical=panels['old403']['safe']>=383 and panels['exposed174']['safe']>=102 and len(panels['exposed174']['collision_ids'])<=41
        if arm.get('practical_marker') is not practical:
            return 'STOP_PREDECESSOR_MARKER_MISMATCH'
    if any(arm['practical_marker'] for arm in arms.values()):
        return 'STOP_EXISTING_ARM_PASSED'
    return 'ELIGIBLE_COMBINED_ARM'
