"""Projection, strict timestamps and finite-sample sign protection, TRAIN only."""
from t1168_io import *
from t1168_compare import compare
def run():
    out=start('RESULT')
    f,stat=compare(out,'INDEPENDENT','MAIN')
    for a,b in [('COLD','INDEPENDENT'),('CUDA','MAIN')]:
        path=out/(a+'_REAR.json')
        assert sha(path)==load(out/(b+'.json'))['forecast'] and load(path)==load(out/(b+'.json'))['findings']['pred']
    data=f['rows'];pred=f['pred']
    assert len(data)==572 and sum(row[0] for row in data.values())==139608
    groups={key:[k for k,v in data.items() if v[1]==tag and (v[0]==300)==full]
            for key,tag,full in [('terminal','rear',True),('earlier','rear',False),('negative','none',True),('competing','front',False)]}
    assert list(map(len,groups.values()))==[5,144,379,44]
    results={};failures={}
    for j,key in enumerate(['D','Y','Z'],2):
        info={};wrong={}
        for tag,ids in groups.items():
            rows=[data[k] for k in ids]
            hit=tag in ('terminal','earlier')
            err=[k for k in ids if data[k][j][6] or data[k][j][7]!=hit]
            miss=sum(not v[j][7] for v in rows) if hit else 0
            fp=sum(v[j][6] for v in rows)
            correct=sum(v[j][0]==(v[0] if hit else 0) for v in rows)
            assert correct==len(rows)-len(err)
            info[tag]=dict(n=len(rows),exact=correct,spurious_steps=fp,missed_at_contact=miss,
                           spurious_cases=sum(v[j][6]>0 for v in rows))
            wrong[tag]=err
        witness_non=min((v[j][4],k) for k,v in data.items())
        witness_hit=min((-v[j][2],k) for k,v in data.items() if v[1]=='rear')
        ok=not any(wrong.values())
        bound=min(witness_non[0],witness_hit[0])
        results[key]=dict(groups=info,passes=ok,nonhit=witness_non,depth=witness_hit,
                          sufficient_radius_m=bound if ok and bound>0 else None)
        failures[key]=wrong
    old=load(R/'t1176_goal_frame/MAIN.json')['findings']
    tails={}
    for k in groups['terminal']:
        tails[k]=dict(nominal_m=[frame[-1][1] for frame in old['events'][k][-1]],
                      tilt_m=[v[2] for v in data[k][2:]],parts=[v[3] for v in data[k][2:]])
    for k,v in data.items():
        assert v[2][0]==(pred[k][0] if pred[k][0]<=v[0] else 0)
        if v[0]==300:assert v[2][:4]==pred[k]
    finish(out,'RESULT','TILTED_REAR_DIAGNOSTIC_ACTOR_NO_GO',comparison=stat,methods=results,failures=failures,
           terminal_cases=tails,train_only=True,training_authorized=False,original_model_unchanged=True,
           posthoc_only=['Y','Z'],probability='NOT_TESTED',permission50='NOT_GRANTED',development_decoded=0,
           direction='UNRESOLVED',gradient='NOT_TESTED')
if __name__=='__main__':run()
