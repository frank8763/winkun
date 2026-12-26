"""Final preflight consistency role. No labels, fitting, or physics."""
from t1205_r1a_io import *
def audit():
    role=os.environ['STAGE_ROLE']; out=start(role)
    cold=load(out/'COLD_BASE.json'); indep=load(out/'INDEPENDENT.json')
    contract=load(out/'COLD_BASE_CONTRACT.json'); aud=load(out/'INDEPENDENT_AUDIT.json')
    assert cold['status']=='INPUT_CONTRACT_AUDIT' and indep['status']=='INDEPENDENT_INPUT_AUDIT_PASS'
    assert cold['labels_read'] is False and indep['labels_read'] is False
    assert contract['fit_count']==aud['fit_count']==648
    assert contract['grid_count']==aud['grid_count']==572
    assert contract['fit_rows_digest']==aud['fit_rows_digest']
    assert contract['grid_array_sha']==aud['grid_array_sha']
    assert indep['independent_match'] is True
    put(out/(role+'_SUMMARY.json'),dict(cold_sha=sha(out/'COLD_BASE.json'),independent_sha=sha(out/'INDEPENDENT.json'),
        fit_count=648,grid_count=572,labels_read=False,independent_match=True,
        physical_steps=0,policy_queries=0,optimizer_steps=0,actor_updates=0))
    finish(out,role,'PREFLIGHT_INPUT_CONTRACT_PASS',fit_count=648,grid_count=572,
           labels_read=False,independent_match=True,summary_sha=sha(out/(role+'_SUMMARY.json')))
if __name__=='__main__': audit()
