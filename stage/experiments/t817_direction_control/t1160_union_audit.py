#!/usr/bin/env python3
"""Cold audit for T1160 branch-vs-union semantics."""
from fractions import Fraction as F
import json,hashlib,time,os
out='stage/runs/t817_direction_control/t1160_union_audit'
def sha(p):
 h=hashlib.sha256(); h.update(open(p,'rb').read()); return h.hexdigest()
main=json.load(open(out+'/MAIN_RESULT.json')); ind=json.load(open(out+'/INDEPENDENT_RESULT.json')); crit=json.load(open(out+'/CRITICAL_SEARCH_V2.json'))
I={(x['mode'],x.get('branch'),x['window']):x for x in ind['grids']}
branch=[]
for x in main['branch_grids']:
 y=I[('branch',x['branch'],x['window'])]; diff=abs(F(x['threshold'])-F(y['epsilon_threshold_m']))
 branch.append({'branch':x['branch'],'window':x['window'],'main_threshold':x['threshold'],'independent_threshold':y['epsilon_threshold_m'],'absolute_difference':str(diff),'pass_1e_9':float(diff)<=1e-9})
union=[]
for x in main['union_grids']:
 y=I[('A_union',None,x['window'])]; diff=abs(F(x['threshold'])-F(y['epsilon_threshold_m']))
 union.append({'window':x['window'],'main_threshold':x['threshold'],'independent_threshold':y['epsilon_threshold_m'],'absolute_difference':str(diff),'pass_1e_9':float(diff)<=1e-9})
crit_union=crit['union_search']; crit_branch=crit['branch_search']
# B branch rows are the B half of the eight-grid interpretation.
bcrit=[x for x in crit_branch if x['branch']=='B']
union_eight_numeric=all(x['pass_1e_9'] for x in union) and all(x['pass_1e_9'] for x in branch if x['branch']=='B')
union_eight_critical=all(x['search'].get('found') and x['search'].get('pair',{}).get('reaches_threshold') for x in crit_union+bcrit)
branch_separate_numeric=all(x['pass_1e_9'] for x in branch)
branch_separate_critical=all(x['search'].get('found') and x['search'].get('pair',{}).get('reaches_threshold') for x in crit_branch)
audit={
 'task':'T1160_A_UNION_AUDIT','status':'UNION_EIGHT_PASS_BRANCH_REQUIREMENT_FAIL','decision':'PROTOCOL_NO_GO','scope':'read_only_union_semantics',
 'physics':0,'real_rows':0,'policy_queries':0,'optimizer_steps':0,'actor_updates':0,'gpu_used':False,
 'branch_numeric_checks':branch,'branch_numeric_match_count':sum(x['pass_1e_9'] for x in branch),'branch_numeric_total':len(branch),
 'branch_separate_numeric_pass':branch_separate_numeric,'branch_separate_critical_pass':branch_separate_critical,
 'union_numeric_checks':union,'union_numeric_match_count':sum(x['pass_1e_9'] for x in union),'union_numeric_total':len(union),
 'eight_grid_union_numeric_pass':union_eight_numeric,'eight_grid_union_critical_pass':union_eight_critical,
 'union_critical_count':sum(x['search'].get('found') and x['search'].get('pair',{}).get('reaches_threshold') for x in crit_union),'union_critical_total':len(crit_union),
 'b_critical_count':sum(x['search'].get('found') and x['search'].get('pair',{}).get('reaches_threshold') for x in bcrit),'b_critical_total':len(bcrit),
 'original_protocol_requires_branch_separate':True,
 'original_protocol_full_pass':False,
 'w4_branch_failure':'A_main W4_100_600 remains 1e-9 mismatch and has no legal equal-opposite critical witness',
 'w4_union_result':'A_union W4_100_600 matches exactly and has a critical witness from A_edge',
 'critical_search_v1_status':'RETAINED_ENGINEERING_FAILURE_WRONG_GAP_FORMULA',
 'critical_search_v2_sha256':sha(out+'/CRITICAL_SEARCH_V2.json'),
 'main_sha256':sha(out+'/MAIN_RESULT.json'),'independent_sha256':sha(out+'/INDEPENDENT_RESULT.json'),
 'actor_gate':'NO-GO','remote':'NOT_VERIFIED','closed_loop_benefit':'NOT_MEASURED','finished_at_ns':time.time_ns()
}
open(out+'/INDEPENDENT_AUDIT.json','w').write(json.dumps(audit,indent=2,sort_keys=True)+'\n')
print(json.dumps({'status':audit['status'],'eight_grid_union_numeric_pass':union_eight_numeric,'eight_grid_union_critical_pass':union_eight_critical,'branch_separate_numeric_pass':branch_separate_numeric,'branch_separate_critical_pass':branch_separate_critical,'branch_numeric_match_count':audit['branch_numeric_match_count'],'branch_numeric_total':audit['branch_numeric_total']},indent=2))
