"""Independent receipt and exit check, no trajectory statistics."""
import json,os,hashlib
from pathlib import Path
from t1145_identity import run,guard,O,PLAN,AUDIT,x,BASE,CURRENT
def check_exit(pair):
    assert len(pair)==2 and all(type(i) is int and i>0 for i in pair)
    filename=Path('/proc')/str(pair[0])/'stat'
    if filename.is_file():
        state=filename.read_text()
        assert int(state[state.rfind(')')+1:].split()[19])!=pair[1]
def audit(g):
    assert not AUDIT.exists()
    plan=json.loads(PLAN.read_bytes());check_exit([plan['pid'],plan['ticks']])
    for k,v in plan['pins'].items():
        g.check();f=x.ROOT/k
        assert f.resolve().is_relative_to(x.ROOT) and hashlib.sha256(f.read_bytes()).hexdigest()==v
    seen={};last=0;roles={}
    for key in ['REGISTRATION','START','RESULT','AUDIT_START','INDEPENDENT','CLOSE_PLAN','LOCAL_READBACK']:
        item=json.loads((O/(key+'.json')).read_bytes())
        pair=[item['pid'],item['ticks']];check_exit(pair);roles[key]=pair
        assert item['wall_ns']>last and item['cpu']==[14] and item['actor_updates']==item['optimizer_steps']==0
        last=item['wall_ns'];seen.setdefault(tuple(pair),[]).append(key)
    assert list(seen.values())==[['REGISTRATION'],['START','RESULT'],['AUDIT_START','INDEPENDENT'],['CLOSE_PLAN'],['LOCAL_READBACK']]
    unique=[list(v) for v in sorted(seen)]
    assert unique==plan['original_exits'] and plan['status_before']==CURRENT
    old=json.loads((O/'LOCAL_READBACK.json').read_bytes());bad=old['retired']
    assert len(bad)==3 and bad[2]==roles['CLOSE_PLAN'] and all(len(row)==17 for row in bad[:2])
    assert bad[:2]==json.loads((O/'CLOSE_PLAN.json').read_bytes())['retired']
    historical=json.loads((O/'REGISTRATION.json').read_bytes())['retired_predecessors']
    assert len(historical)==138
    for pair in historical:check_exit(pair)
    guard(g);x.write(AUDIT,dict(status='PASS_IDENTITY_AUDIT',plan=hashlib.sha256(PLAN.read_bytes()).hexdigest(),records=roles,
        historical_exits=len(historical),original_exits=unique,original_retired_valid=False,verified_inputs=len(plan['pins']),
        scientific_repeats=0,resources=g.stats(),**x.identity(),**BASE))
    print('independent exits',unique,x.sha(AUDIT))
if __name__=='__main__':run(audit)
