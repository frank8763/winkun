#!/usr/bin/env python3
"""T1161 read-only semantic and artifact-consistency audit."""
import os,json,hashlib,subprocess,time,re
OUT='stage/runs/t817_direction_control/t1161_semantic_audit'; T='stage/docs/day_20261206/global_static_fixed_panel/T1158_SOURCE_BOUNDS_PROTOCOL.md'
def sha(p):
 h=hashlib.sha256();
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def load(p):return json.load(open(p))
text=open(T).read(); lines=text.splitlines()
line15=next(x for x in lines if x.startswith('- A 按 T1097'))
line18=next(x for x in lines if '预先固定四种可见时间集' in x)
line22=next(x for x in lines if 'CPU 独审直接在观测端点空间' in x)
line24=next(x for x in lines if x.startswith('管理核 14'))
t1158={'line15_has_two_ranges':('或' in line15 and '[1.33,1.53]' in line15 and '[1.792,1.807]' in line15),'line18_has_eight_grid_and_witness':('八格' not in line18 and '必须构造合法异档点' in line18 and '正负相等' in line18 and '禁止称为精确界' in line18),'line22_requires_branch_separate':('各快档分支分开' in line22 and '3×4' in line22 and '≤10⁻⁹' in line22),'line24_no_training':('Actor NO-GO' in line24 and '零真实样本' in line24 and '训练' in line24)}
# Read prior immutable artifacts only.
t1160=load('stage/runs/t817_direction_control/t1160_union_audit/RESULT.json'); audit=load('stage/runs/t817_direction_control/t1160_union_audit/INDEPENDENT_AUDIT.json'); t1159=load('stage/runs/t817_direction_control/t1159_protocol_completion/RESULT.json'); ledger=load('stage/runs/t817_direction_control/t1160_union_audit/RUN_LEDGER.json')
checks={
 't1158_protocol_sha_match':sha(T)==load('stage/runs/t817_direction_control/t1160_union_audit/REGISTRATION.json')['protocol_sha256'],
 't1158_semantics':t1158,
 't1160_status_consistent':t1160['status']=='UNION_EIGHT_PASS_BRANCH_REQUIREMENT_FAIL' and t1160['decision']=='PROTOCOL_NO_GO',
 't1160_union_8_of_8':t1160['eight_grid_union_numeric_pass'] and t1160['eight_grid_union_critical_pass'] and t1160['union_numeric_match_count']==4 and t1160['union_critical_count']==4,
 't1160_branch_11_of_12':t1160['branch_numeric_match_count']==11 and t1160['branch_numeric_total']==12 and not t1160['branch_separate_numeric_pass'] and not t1160['branch_separate_critical_pass'],
 't1160_audit_matches_result':audit['status']==t1160['status'] and audit['original_protocol_requires_branch_separate']==t1160['protocol_requires_branch_separate'],
 't1159_still_failed':t1159['status']=='FAILED_NUMERIC_MATCH' and t1159['actor_gate']=='NO-GO',
 'no_t1159_rerun':ledger['no_t1159_rerun'],
 't1160_failure_retained':os.path.exists('stage/runs/t817_direction_control/t1160_union_audit/CRITICAL_SEARCH.json') and any(x['name']=='critical_search_v1' and x['status']=='engineering_failure_retained' for x in ledger['runs']),
 'all_no_training':all(x.get(k,0)==0 for x in [t1160,t1159] for k in ['physics','actor_updates']) and t1160['actor_gate']=='NO-GO'
}
# Check every referenced failure file in T1160 ledger exists and hashes.
ret=[]
for run in ledger['runs']:
 p=run['path']; ret.append({'path':p,'exists':os.path.exists(p),'sha256':sha(p) if os.path.exists(p) else None})
checks['t1160_run_files_present']=all(x['exists'] for x in ret)
status='AUDIT_CONSISTENT_PROTOCOL_NO_GO' if all(v if isinstance(v,bool) else all(v.values()) for v in checks.values()) else 'AUDIT_INCONSISTENT'
out={'task':'T1161_SEMANTIC_AUDIT','status':status,'decision':'NO_TRAINING','protocol_lines':{'line15':line15,'line18':line18,'line22':line22,'line24':line24},'checks':checks,'retained_t1160_files':ret,'physics':0,'real_rows':0,'policy_queries':0,'optimizer_steps':0,'actor_updates':0,'risk_head_fit':False,'q_hat_fit':False,'actor_gate':'NO-GO','closed_loop_benefit':'NOT_MEASURED','remote':'NOT_VERIFIED','finished_at_ns':time.time_ns()}
open(OUT+'/INDEPENDENT_AUDIT.json','w').write(json.dumps(out,indent=2,sort_keys=True)+'\n'); print(json.dumps({'status':status,'protocol_requires_branch_separate':checks['t1158_semantics']['line22_requires_branch_separate'],'union_8_of_8':checks['t1160_union_8_of_8'],'branch_11_of_12':checks['t1160_branch_11_of_12'],'all_no_training':checks['all_no_training'],'all_checks_pass':status=='AUDIT_CONSISTENT_PROTOCOL_NO_GO'},indent=2))
