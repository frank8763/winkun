"""Two-route comparison for the registration-only input audit."""
from t1205_io import *
def run():
    out=start('RESULT')
    a=load(out/'COLD_BASE.json'); b=load(out/'MAIN_BASE.json')
    assert a['status']=='INPUT_CONTRACT_AUDIT' and b['status']==a['status']
    for x in [a,b]:
        assert x['labels_read'] is False and x['optimizer_steps']==x['actor_updates']==0
        assert x['physics']==x['policy_queries']==0
        assert load(out/(x['role']+'_CONTRACT.json'))['fit_count']==648
    ca=load(out/'COLD_BASE_CONTRACT.json'); cb=load(out/'MAIN_BASE_CONTRACT.json')
    assert ca==cb
    finish(out,'RESULT','INPUT_CONTRACT_MATCH',fit_count=648,grid_count=572,
           labels_read=False,physics=0,policy_queries=0,optimizer_steps=0,actor_updates=0,
           contract_sha=sha(out/'COLD_BASE_CONTRACT.json'))
if __name__=='__main__':run()
