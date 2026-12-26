from t1178_control import *
def run():
    out=start('RESULT')
    rows=[load(out/(k+'.json')) for k,_ in load(out/'REGISTRATION.json')['roles'] if k!='RESULT']
    counts={name:sum(r[name] for r in rows) for name in ['physics','policy_queries','init_forward']}
    assert list(counts.values())==[2062800,20628,2292]
    checks={r['role']:{k:r[k] for k in ['numeric_poses','max_pose_delta','agreement','missing']} for r in rows if r['role'].startswith('CHECK')}
    assert len(checks)==2
    finish(out,'RESULT','PREDICTIONS_SEALED_UNSCORED',**counts,windows=checks,labels_read=False,training_authorized=False,
           development_decoded=0,assessment='T1179_ONLY',rejected=sum(len(x['missing']) for x in checks.values()))
if __name__=='__main__':run()
