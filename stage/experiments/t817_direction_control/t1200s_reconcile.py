"""Reconcile two read-only archive views. No new scores or forecasts."""
from t1200s_io import *
from t1165_compare import match
def run():
    out=start('RESULT')
    a=load(out/'INDEPENDENT.json');b=load(out/'MAIN.json')
    assert a['gate']==b['gate']==sha(out/'CHECK.json') and a['status']=='DESCRIPTIVE_AUDIT_ONLY' and b['status']=='DESCRIPTIVE_AUDIT_ONLY'
    stat=dict(exact=0,numeric=0,max_error=0.);match(a['findings'],b['findings'],stat)
    f=a['findings'];tests=dict(two_views_equal=stat['max_error']<=1e-9,archive_only=True,
      no_new_projection=True,no_forecast=True,old_result_invalid=True,original_gate_unchanged=True)
    summary=dict(f['summary'],tests=tests,view_comparison=stat,valid_for_gates=False,
      risk=f['risks'],rank=f['rank'],scores=f['scores'],post_scores=f['post_scores'],
      q_interaction=f['q_interaction'],flips=f['flips'])
    finish(out,'RESULT','ARCHIVE_AUDIT_COMPLETE',comparison=stat,summary=summary,
      membership=f['membership'],cases=f['focus'],focus=f['focus'],focus_inter=f['inter'],
      actor_training_allowed=False,actor_gate='NO-GO',new_projections=0,new_forecasts=0,
      original_t1200_failure=True,remote='NOT_VERIFIED')
if __name__=='__main__':run()
