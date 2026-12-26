#!/usr/bin/env python3
"""Cold audit of the two T1159 result files, without importing either route."""
from fractions import Fraction as F
import json, hashlib, os, time
OUT='stage/runs/t817_direction_control/t1159_protocol_completion'
def sha(p):
 h=hashlib.sha256(); h.update(open(p,'rb').read()); return h.hexdigest()
def load(p): return json.load(open(p))
main=load(OUT+'/MAIN_RESULT.json'); ind=load(OUT+'/INDEPENDENT_RESULT.json')
M={(x['branch'],x['window']):x for x in main['windows']}
checks=[]
for x in ind['grids']:
 k=(x['branch'],x['window']); y=M[k]
 a=F(y['epsilon_threshold_m']); b=F(x['epsilon_threshold_m']); diff=abs(a-b)
 checks.append({'branch':k[0],'window':k[1],'main_threshold':str(a),'independent_threshold':str(b),'absolute_difference':str(diff),'pass_1e_9':float(diff)<=1e-9})
eight_checks=[c for c in checks if c['branch'] in ('A_main','B')]
edge_checks=[c for c in checks if c['branch']=='A_edge']
audit={
 'task':'T1159_PROTOCOL_COMPLETION','status':'FAILED_NUMERIC_MATCH','scope':'read_only_math_audit',
 'main_sha256':sha(OUT+'/MAIN_RESULT.json'),'independent_sha256':sha(OUT+'/INDEPENDENT_RESULT.json'),
 'main_script_sha256':sha('stage/experiments/t817_direction_control/t1159_main.py'),
 'independent_script_sha256':sha('stage/experiments/t817_direction_control/t1159_independent.py'),
 'physics':0,'real_rows':0,'policy_queries':0,'optimizer_steps':0,'actor_updates':0,'gpu_used':False,
 'main_status':main['status'],'independent_status':ind['status'],
 'main_grid_count':len(main['windows']),'independent_grid_count':len(ind['grids']),
 'all_16_vectors':all(x['vector_count']==16 for x in ind['grids']),
 'eight_counterexamples':main['eight_counterexamples'],
 'intermediate_point_max_all':main['intermediate_point_max_all'],
 'mixed_group_separation':main['mixed_group_separation'],
 'speed_overlap_verified':main['speed_overlap_verified'],
 'numeric_checks':checks,
 'numeric_match_count':sum(c['pass_1e_9'] for c in checks),
 'numeric_total':len(checks),
 'numeric_match_1e_9':all(c['pass_1e_9'] for c in checks),
 'eight_grid_checks':eight_checks,
 'eight_grid_match_count':sum(c['pass_1e_9'] for c in eight_checks),
 'eight_grid_total':len(eight_checks),
 'eight_grid_numeric_match_1e_9':all(c['pass_1e_9'] for c in eight_checks),
 'auxiliary_edge_checks':edge_checks,
 'failed_items':['eight_grid_numeric_match','tolerance_1e_9_record'] if not all(c['pass_1e_9'] for c in eight_checks) else [],
 'actor_gate':'NO-GO','remote':'NOT_VERIFIED','closed_loop_benefit':'NOT_MEASURED',
 'finished_at_ns':time.time_ns()
}
open(OUT+'/INDEPENDENT_AUDIT.json','w').write(json.dumps(audit,indent=2,sort_keys=True)+'\n')
print(json.dumps({'status':audit['status'],'counterexamples':audit['eight_counterexamples'],'intermediate':audit['intermediate_point_max_all'],'mixed':audit['mixed_group_separation'],'vectors':audit['all_16_vectors'],'numeric_match_count':audit['numeric_match_count'],'numeric_total':audit['numeric_total'],'numeric_match_1e_9':audit['numeric_match_1e_9'],'failed_items':audit['failed_items']},indent=2))
