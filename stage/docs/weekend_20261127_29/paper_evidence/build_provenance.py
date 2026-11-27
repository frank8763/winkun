"""Machine-readable claim anchors, audits and immutable evidence hashes.

Standard library only. Never imports an actor, loader, simulator or optimizer.
"""
from pathlib import Path
import gzip,hashlib,json,os,time
os.sched_setaffinity(0,{15})
START=time.time();B=Path(__file__).resolve().parent;ROOT=B.parents[3];W=B.parent
assert (ROOT/'AGENTS.md').exists()
FILES={};CLAIMS=[];ARTIFACTS={}

def source(path,role='numeric_anchor'):
    p=Path(path);p=p if p.is_absolute() else ROOT/p
    blob=p.read_bytes();v=dict(path=str(p),sha256=hashlib.sha256(blob).hexdigest(),bytes=len(blob),role=role)
    key=str(p);FILES[key]=v
    return p,v,json.loads(blob) if p.suffix=='.json' else blob

def pointer(obj,path):
    if not path:return obj
    for token in path.strip('/').split('/'):
        token=token.replace('~1','/').replace('~0','~');obj=obj[int(token)] if isinstance(obj,list) else obj[token]
    return obj

def claim(id,study,file,ptr,expected,exposure,scope,missing=None):
    p,ref,data=source(file);actual=pointer(data,ptr);assert actual==expected,(id,actual,expected)
    CLAIMS.append(dict(id=id,study=study,value=actual,source_path=str(p),source_sha256=ref['sha256'],json_pointer=ptr,
        exposure=exposure,inference_scope=scope,missing_measurements=missing or [],new_independent_samples_from_this_audit=0))

def inspect_artifacts(obj,origin):
    if isinstance(obj,dict):
        if isinstance(obj.get('path'),str) and isinstance(obj.get('sha256'),str) and len(obj['sha256'])==64:
            p=Path(obj['path'])
            if p.is_absolute() and str(p).startswith(str(ROOT)):
                assert p.exists(),('Missing declared immutable artifact',str(p),origin)
                digest=hashlib.sha256(p.read_bytes()).hexdigest();assert digest==obj['sha256'],('Artifact hash drift',str(p),origin)
                key=str(p)
                if key in ARTIFACTS:assert ARTIFACTS[key]['sha256']==digest
                else:ARTIFACTS[key]=dict(path=key,sha256=digest,bytes=p.stat().st_size,referenced_from=[])
                if origin not in ARTIFACTS[key]['referenced_from']:ARTIFACTS[key]['referenced_from'].append(origin)
        for v in obj.values():inspect_artifacts(v,origin)
    elif isinstance(obj,list):
        for v in obj:inspect_artifacts(v,origin)

# Original independent asset: unique physical tasks, never denominator412/407.
r=ROOT/'stage/runs/t698_cross_representation_success';_,_,p=source(r/'protocol.json');_,_,s=source(r/'evaluation/summary.json');_,_,model=source(r/'fit/summary.json')
_,metadata,blob=source(r/'evaluation/cases.jsonl.gz','raw_case_metadata');rr=[json.loads(x) for x in gzip.decompress(blob).decode().splitlines()]
policy=model['model']['policy_hash'];rr=[x for x in rr if x['policy_hash']==policy and not x['role'].startswith('exact')]
assert len(rr)==431 and len({x['job_id'] for x in rr})==431
safe=lambda x:x['complete'] and x['success'] and not x['collision'] and ('fullfield_start_pose' not in x['request']['job'] or not x['field_boundary'])
success={x['job_id'] for x in rr if safe(x)};core=set(p['core407_ids']);assert len(success)==412 and len(success&core)==398 and len(success-core)==14
claim('T698_core_safe','T698',r/'evaluation/summary.json','/full407/success',398,'exposed expanded supervision','single distinct retained model; core407')
CLAIMS.append(dict(id='T698_supplemental_safe',study='T698',value=14,source_path=metadata['path'],source_sha256=metadata['sha256'],derivation='same finalpolicy,exclude exact roles,safe=complete&success&!collision&(!fullfield || !field_boundary),uniquejobIDs minus protocol.core407_ids',protocol_path=str(r/'protocol.json'),protocol_sha256=FILES[str(r/'protocol.json')]['sha256'],core=398,total_distinct_safe=412,supplemental_safe_ids=sorted(success-core),exposure='exposed expanded supervision',inference_scope='not412/407; not union with another policy',new_independent_samples_from_this_audit=0))
claim('T743_old410_safe','T743','stage/runs/t743_coupled_support/candidate_old410/summary.json','/success',410,'exposed old tasks','correct registered classifier; old403+source7',missing=['later protected candidate full174/layout72/other24'])
claim('T743_new174_safe','T743','stage/runs/t743_coupled_support/candidate_new174/summary.json','/success',82,'exposed training/development tasks','candidate same model; corrected prior aggregate')
source('stage/docs/day_20261127/t743/VERIFIED_FINDINGS.md','authoritative_aggregate_correction_preserves_original')
q=lambda name:W/name/'PAIRED_RESULTS.json'
claim('T751_acquisition_safe','T751',q('t751'),'/candidate/safe',2,'train3 plus exposed development1','local4 only',missing=['old403 for broad acquisition hybrid','unseen maps'])
claim('T751_formal_updates_per_role','T751',q('t751'),'/learning/formal_Actor_each_role',16,'new true RL data, fixed16batches','preflight1each role is additional; total17each')
claim('T752_normal18_safe','T752',q('t752'),'/baseline_normal/safe',14,'fixed exposed18 panel','not old403 retention')
claim('T752_broad_hybrid_safe','T752',q('t752'),'/arms/candidate/safe',5,'fixed exposed18 panel','negative integration evidence; do not report only localgains')
claim('T752_broad_hybrid_collision','T752',q('t752'),'/arms/candidate/collisions',1,'fixed exposed18 panel','all failure flags retained')
claim('T753_protected_histories','T753',W/'t753/unexecuted_helper_recovery/PAIRED_RESULTS.json','/protected_cases',529,'all529 used to construct support','qualification only; original rootFAILED preserved',missing=['new native ability','fresh old403 in T753'])
claim('T753_protected_decisions','T753',W/'t753/unexecuted_helper_recovery/PAIRED_RESULTS.json','/protected_decisions',111851,'correlated decisions from529 exposed histories','not111851 independent tasks')
for arm,n in [('latched',16),('instantaneous',14)]:
    for panel,k,value in [('old403','old403_safe',403),('source7','source7_safe',7),('new18','new18_safe',n)]:
        claim('T754_'+arm+'_'+panel,'T754',q('t754'),'/arms/'+arm+'/'+k,value,'finite exposed support/training/development panels','fresh native original dual capacity',missing=['complete new174','complete layout72','complete other24'])
claim('T754_dual_tensor_bytes','T754',q('t754'),'/deployment_tensor_bytes',5567648,'fixed deployed models and gate','not original normal capacity')
for study,normal,candidate,n in [('t755',0,2,8),('t761',0,1,4)]:
    for arm,value in [('normal',normal),('latched',candidate)]:
        claim(study.upper()+'_'+arm+'_safe',study.upper(),q(study),'/arms/'+arm+'/total_safe',value,'prospective fixed panel before model evaluation','T755 eight related pairs;T761 four scene/start pairs from one generator family, do not pool')
        coll=5 if study=='t755' else 3
        claim(study.upper()+'_'+arm+'_collisions',study.upper(),q(study),'/arms/'+arm+'/collisions',coll,'prospective fixed panel','no reduction in collision totals; exact repeats add0independentcases')
claim('T757_first_opportunity_safe','T757',q('t757'),'/result/safe',False,'post-T755 fixed diagnostic counterfactual','not deployment or expertlabels')
claim('T758_oracle_safe','T758',q('t758'),'/tally/safe',0,'five fixed diagnostic leadpoints','not one deployablepolicy score')
claim('T758_oracle_collisions','T758',q('t758'),'/tally/collision',5,'five fixed diagnostic leadpoints','does not establish globaluncontrollability')
claim('T759_risk_qualification','T759',q('t759'),'/risk_signal_qualification',False,'train6 qualification and validation4 not fitted','allrisklabels1; no learner admitted')
claim('T759_learner_admitted','T759',q('t759'),'/second_learner_admitted',False,'qualification only','no fictional actorcritic')
claim('T760_unique_tensor_bytes','T760',W/'t760/SHARED_INFERENCE_RESULTS.json','/unique_tensor_bytes',2945672,'436 already observed traces','47.09%belowdual;166012aboveoriginalnormal')
claim('T760_sequences_bitwise','T760',W/'t760/SHARED_INFERENCE_RESULTS.json','/all436existing_observation_sequences_bitwise',True,'436 already observed traces','not new native success/universalequivalence')
claim('T760_live_actorstep_ratio','T760',W/'t760/SHARED_INFERENCE_RESULTS.json','/roles/live/ratio_shared_over_old',.9082598253233903,'interleaved saved observations','not native simulator throughput')
claim('T760_independent_actorstep_ratio','T760',W/'t760/SHARED_INFERENCE_RESULTS.json','/roles/independent/ratio_shared_over_old',.9008002815447487,'same observed catalog reverseorder','independent codepath not independenttrainingseed')
claim('T762_not_admitted','T762',W/'t762/NOT_ADMITTED.json','/registered',False,'engineering preparation only','not algorithm negative or mask result',missing=['native mask evaluation','actualhelpercompleted','timelyPREFLIGHTPASS'])
claim('T762_native_consumed','T762',W/'t762/NOT_ADMITTED.json','/actual_native',0,'engineering preparation only','allfailedsource/raw preserved')
# Audit/status chain plus all directly declared member-hash references in main
# scientific summaries. Does not pretend every old raw byte was re-audited.
for study in ['t751','t752','t753/unexecuted_helper_recovery','t754','t755','t757','t758','t759','t760','t761']:
    d=W/study
    for name in ['PAIRED_RESULTS.json','SHARED_INFERENCE_RESULTS.json','FINAL_CHECK.json','POST_FINALIZER_CHECK.json','FINAL_ACCOUNTING.json']:
        if (d/name).exists():
            _,_,data=source(d/name,'audit_or_result_chain');inspect_artifacts(data,str(d/name))
for folder in [r/'evaluation',ROOT/'stage/runs/t743_coupled_support/candidate_old410',ROOT/'stage/runs/t743_coupled_support/candidate_new174']:
    for name in ['audit.json','summary.json']:
        if (folder/name).exists():source(folder/name,'audited_panel_source')
for id,root in [('T751','t751_committed_recovery_rl'),('T752','t752_recovery_retention18'),('T754','t754_protected_option_validation'),('T755','t755_heldout_option_generalization'),('T759','t759_action_risk_signal'),('T760','t760_exact_shared_backbone'),('T761','t761_shared_native_transfer')]:
    for f in (ROOT/'stage/runs'/root).glob('**/audit.json'):source(f,'original_independent_audit')
# Explicit exposure/missing metadata belongs alongside every claim; nstate!=ncase.
out=dict(schema='stage.finite_claim_provenance.v1',epoch=time.time(),state='VERIFIED_SAVED_METADATA_ANCHORS_AND_DECLARED_ARTIFACT_SHA',claims=CLAIMS,sources=list(FILES.values()),direct_member_SHA_verified=list(ARTIFACTS.values()),validation_scope='sourceJSONpointers and samepolicyT698metadataaggregation; directlydeclaredpathSHA references; original auditfiles hashed, NOT rerun full model/native/fullraw audit',new_native=0,new_policy_forward=0,new_optimizer=0,new_independent_samples=0,originals_deleted=0,remote='DEFERRED',transport=0,metadata_budget_upper_once180=True,actual_seconds=time.time()-START)
(B/'CLAIM_PROVENANCE.json').write_text(json.dumps(out,indent=2)+'\n')
lines=['# Machine-readable provenance audit','',f"Verified {len(CLAIMS)} numeric/state anchors, {len(FILES)} evidence-source files and {len(ARTIFACTS)} directly declared artifact SHA references. No model/simulator/optimizer execution.",'','| Claim | Value | Exposure / scope |','|---|---|---|']
for c in CLAIMS:lines.append(f"|{c['id']}|{c['value']}|{c['exposure']}; {c['inference_scope']}|")
lines+=['','Complete paths, SHA256, JSON pointers, original independent audits and missing fields are in CLAIM_PROVENANCE.json. This checks saved claims against the original files, not a new full scientific audit or sample. T698412distinct is verified as398core+14different supplemental starts with the samepolicy, excluding exactroles; no model unions. T762 remains unregistered and missing native mask results.']
(B/'PROVENANCE_AUDIT.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(dict(state=out['state'],claims=len(CLAIMS),source_files=len(FILES),direct_artifacts=len(ARTIFACTS),actual_seconds=out['actual_seconds'])))
