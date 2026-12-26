"""One metadata restoration only, after the original terminal serializer failed."""
from t1189_boundary import *
from t1189_reconcile import summarize,sign
from t1165_compare import match
O=R/'t1189_half_wheel_pose'
OLD={"COLD5.json":"12e6e8f7da10230c9290d31a724cede281346eff0351293bdbf7b49d707ba318","COLD5.npy":"dfc10e7e824f9bb06549d510716cf78e75940da90cb6e0b76033fc2e0b8d3b55","COLD5_IDENTITY.json":"6758c51c5d39ffd23aa37608f9037f8e9cc81fd1089f3f03a4abae45582d7528","COLD5_START.json":"c93a2b71f584a5ada84a35691dc78c4bf32997380f9060801b5cbc01736f7272","COLD6.json":"ec6fba0eab0dea3c41c45708bb15544b535d1cd947ed4dda49ae753f1fcbe5f6","COLD6.npy":"5ab46f6ba453f97021cdb980f402d33df21e1c4e0ee513344ff2c500553349fa","COLD6_IDENTITY.json":"d5aef67dcfa88d2e69a680382abd6d9a46df05e33f083773b4d60abca4a938d1","COLD6_START.json":"55a3bd53b3371d28e7278a5196cf7b6771552c04ca71f0acf7465aea806a06eb","FAILURE_1797747373128984084.json":"710c6e1df32b0d91bbffc99001aa1586e267b8500f46c19c1557b0bf5767c556","INDEPENDENT.json":"89575ddb4977f39c14fe20097ca1dff2bbe47653525ade6e8cca355e081025d1","INDEPENDENT_IDENTITY.json":"2e5a9ad50f2c8cfc808536a4c402962c3faca6711ab570cb0b1bf5bad766d4a3","INDEPENDENT_START.json":"3e25beb7f5d79fb5dcef16e8abf6a1ddece91225cb40192a263b19025e6f0dbb","MAIN.json":"18398f8019af0f5a85cad899628e15236a246fff7dd86ce5e2a3a524cf1745a7","MAIN5.json":"d196d70343fbd51a0d91cd738f4798fac5f6425b37527adce554f621d4a62305","MAIN5.npy":"dfc10e7e824f9bb06549d510716cf78e75940da90cb6e0b76033fc2e0b8d3b55","MAIN5_IDENTITY.json":"2b78915833f3c18c92d6c3f2950620e60d74c58f4e08a9b987748fe87724181e","MAIN5_START.json":"7433c534e6e3347197ea518003f9f61d2daf3777758bad0da3996f6fdf97399e","MAIN6.json":"cfbce72b341b29d2cddb3aeb90ef46dd337af075a3e5aaf773d431d6b342934b","MAIN6.npy":"5ab46f6ba453f97021cdb980f402d33df21e1c4e0ee513344ff2c500553349fa","MAIN6_IDENTITY.json":"4fd446033acfdf2a1c3e95799c58722b38035eb16343f42fdc56e5db55ee7e90","MAIN6_START.json":"9a52c8e55d4dbd5191f01eecc1f2b160b55423d1425a63a12aca2c5348aec9b0","MAIN_IDENTITY.json":"ebef26a6ed23c424aff205b8c7555ef7c0f8e6c0d704a7a1ab92a46267d25023","MAIN_START.json":"6d5ccc8671c8991d3632e0149720d2a19975f3d056db8fa380ef7323c9837b94","REGISTRATION.json":"342686e445da7d937e5558605f12e819b6da1702f074ffefabb26fef2768a7fd","RESULT_IDENTITY.json":"a854af960141352954ba2141727988104572a0fcc3873e35be6f8413a3b209d3","RESULT_START.json":"03c474998a0b0021c9bd74b8cf357fdc15ebc98e8865413f83e8b9fb9054f823"}
RH=OLD['REGISTRATION.json']
HAND=D/'T1189_RESULT_HANDOFF.md'
def check():
    verify({rel(O/k):h for k,h in OLD.items()})
    assert sha(HAND)=='b9753963415bfab5776687819fe1aff005448500cd05139c939f4619587b7fa4'
    assert sha(S)==load(O/'REGISTRATION.json')['prior_status']
    assert {p.name for p in O.glob('FAILURE*')}=={'FAILURE_1797747373128984084.json'}
    assert not (O/'STOP').exists()
def restore(out):
    roles=['COLD5','MAIN5','COLD6','MAIN6','INDEPENDENT','MAIN']
    files={u:load(out/(u+'.json')) for u in roles}
    for r,u in zip(roles,roles[1:]+['RESULT']):
        assert files[r]['wall_ns']<load(out/(u+'_START.json'))['wall_ns']
    pose={}
    for k in ('5','6'):
        for prefix in ('COLD','MAIN'):
            v=files[prefix+k];verify(v['arrays'])
            assert not v['labels_read'] and not v['read_other'] and v['source']==sha(T84/(prefix+k+'.npy'))
        assert OLD['COLD'+k+'.npy']==OLD['MAIN'+k+'.npy']
        assert files['COLD'+k]['names']==files['MAIN'+k]['names']
        pose[k]=[572*101*13,0.]
    a,b=[files[r]['findings'] for r in roles[-2:]]
    assert files['INDEPENDENT']['read_main'] is False
    compare=dict(exact=0,numeric=0,max_error=0.)
    match(a,b,compare)
    assert b['lines']==482808 and b['decoded']==114297 and len(b['pair_Q'])==286
    prior=load(T88/'RESULT.json');before=load(T87/'RESULT.json')
    groups=prior['groups'].copy();rev=groups.pop('reversals')
    groups['all']=sorted(b['pair_Q'])
    blocks=dict(all=sorted(b['records']['5']['inter']),true=rev)
    assert blocks['true']==before['blocks']['true']
    assert sorted(k for k,((y,q,*_),_) in b['pair_Q'].items() if sign(y)!=sign(q))==groups['current_wrong']
    s1=summarize(a,groups,blocks);s2=summarize(b,groups,blocks)
    check=dict(exact=0,numeric=0,max_error=0.);match(s1,s2,check)
    cases={}
    for name,x in prior['cases'].items():
        item=before['cases'][name];key=x['pair']
        cases[name]=dict(pair=key,steps=x['steps'],event=x['event'],rear=x['rear'],front=x['front'],
            arms={k:b['records'][k]['arms'][name] for k in ['5','6']},q=b['pair_Q'][key],
            prior_pred_minus_truth_E_L=[y[8:14] for y in item['motion'][1]])
    assert len(cases)==28
    finish(out,'RESULT','WHEEL_IDENTITY_AUDITED_ACTOR_NO_GO',physics=0,policy_queries=0,
        train_only=True,training_authorized=False,comparison=compare,summary_check=check,pose=pose,
        original_score_unchanged=True,prior_eligibility=prior['prior_eligibility'],
        development_decoded=0,direction='UNRESOLVED',whole_run_50mm='NOT_PASSED',unseen_layouts='NOT_TESTED',
        records_hash={r:sha(out/(r+'.json')) for r in roles},groups=groups,blocks=blocks,cases=cases,
        stats=s2,closure=[a['identity_max'],b['identity_max']],endpoints=[a['endpoint_max'],b['endpoint_max']],
        original_compare='FAILED_TICKS_COLLISION',recovered_from_records=True,log_rows=b['lines'],decoded=b['decoded'])

def run():
    signal.signal(signal.SIGALRM,timeout);signal.alarm(140)
    with locked():
        check();assert set(p.name for p in O.iterdir())==set(OLD)
        r=load(O/'REGISTRATION.json');verify(r['pins'])
        identities=[load(O/n) for n in OLD if n.endswith('.json')]
        retire(r['retired']+[(w['pid'],w['ticks']) for w in identities])
        extra={rel(p):sha(p) for p in [HAND,E/'t1189_restore.py',E/'t1189_seal.py']}
        put(O/'CONTINUATION.json',dict(**health(),extra=extra,original=OLD,registration=RH,
            sec=140,allowed='JSON table restoration only',original_compare='FAILED',
            error="TypeError: dict() got multiple values for keyword argument 'ticks'"))
        os.environ['STAGE_REG_HASH']=RH
        try:
            restore(O);check();verify(extra);verify(r['pins'])
            done={rel(O/n):sha(O/n) for n in OLD if n.endswith('.npy') or n in
                  ['MAIN.json','INDEPENDENT.json','COLD5.json','MAIN5.json','COLD6.json','MAIN6.json']}
            done[rel(O/'RESULT.json')]=sha(O/'RESULT.json')
            verify(done);assert bytes_used(O)<120*2**20
            put(O/'CLOSEOUT.json',dict(**BASE,**health(),registration=RH,continuation=sha(O/'CONTINUATION.json'),
                completed=done,attempts=dict(COLD5=1,MAIN5=1,COLD6=1,MAIN6=1,MAIN=1,INDEPENDENT=1,RESULT=1,METADATA_RESTORE=1),
                original_compare='FAILED',summary_calls=2,metadata_comparisons=2,scientific_restarts=0))
            print('RESTORED',sha(O/'RESULT.json'),sha(O/'CONTINUATION.json'),load(O/'RESULT.json')['comparison'])
        except BaseException:
            put(O/('FAILURE_'+str(time.time_ns())+'.json'),dict(**who(),phase='METADATA_RESTORE',trace=traceback.format_exc()))
            raise
if __name__=='__main__':run()
