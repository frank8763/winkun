"""Write H scores using only packets through 0.8 seconds before dispatch of any branch."""
from t1026_early import *
from t988_pairs import balanced
def run():
    out=R/'t1027_intervention';auth=D/'T1027_INTERVENTION_AUTHORIZATION.json'
    s.pilot.OUT=out;s.pilot.AUTH=auth
    assert not (out/'measure').exists() and not (out/'schedule').exists()
    a=read(auth);manifest=OUT/'FROZEN.json'
    assert fixed.sha(manifest)==a['frozen']==read(OUT/'audit/RESULT.json')['weights']
    model=read(manifest);loc=balanced(80)[1];centers=s.end('center');obs=[]
    for j in range(80):
        guard();slot,k=loc[j];ep=out/'center'/f'slot{slot}'/str(k)
        row=read(ep/'DONE.json');assert row==centers[j] and row['key']==f'L{j:02d}' and row['arm']=='center'
        assert fixed.sha(ep/'trace.npz')==row['hashes']['trace.npz']
        with np.load(ep/'trace.npz',allow_pickle=False) as f:obs.append(dict(x=feature(f['states'][:5],False)))
    x,ok=arrays(obs)
    write(out/'PREDICTIONS.json',dict(scores=predict(x,ok,model).tolist(),observed=ok.tolist(),center_sha=fixed.sha(out/'center/RESULT.json'),
        freeze=a['frozen'],prefix_seconds=.8,issued_ns=time.time_ns(),fit=0,pid=os.getpid(),ticks=fixed.base.service.startticks(os.getpid())))
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:run()
        except BaseException:
            write(R/'t1027_intervention/FAILURE_predict.json',dict(error=traceback.format_exc()))
            raise
