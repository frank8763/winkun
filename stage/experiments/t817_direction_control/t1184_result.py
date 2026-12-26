from t1178_control import *
def run():
    out=start('RESULT')
    rows=[load(out/(k+'.json')) for k,_ in load(out/'REGISTRATION.json')['roles'] if k!='RESULT']
    counts={name:sum(r[name] for r in rows) for name in ['physics','policy_queries','init_forward']}
    assert list(counts.values())==[2062800,20628,2292]
    checks={r['role']:{k:r[k] for k in ['numeric_poses','max_pose_delta','agreement','missing','observations']} for r in rows if r['role'].startswith('CHECK')}
    assert len(checks)==2
    total=rows[0]['corrections']+sum(c['observations']['total'] for c in checks.values())
    assert total==13752
    for k in (5,6):
        for tag in ('COLD','MAIN'):
            fn=f'{tag}{k}.json'
            a=load(R/'t1181_visible_state'/fn)['findings'];b=load(out/fn)['findings']
            assert a.keys()==b.keys() and len(b)==572
            for n,v in b.items():
                assert a[n]['input']==v['input'] and a[n]['actions'][0]==v['actions'][0] and a[n]['people']==v['people']
    finish(out,'RESULT','PREDICTIONS_SEALED_UNSCORED',**counts,corrections=total,identical_inputs=True,windows=checks,labels_read=False,training_authorized=False,
           development_decoded=0,wheel_updates=2292,assessment='T1185_ONLY',rejected=sum(len(x['missing']) for x in checks.values()))
if __name__=='__main__':run()
