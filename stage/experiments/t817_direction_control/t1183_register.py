import t1178_control as ctl
from t1178_control import *
S0='b6a10d078ac5bab5226971061c07555d89230724a714c6c2fabe79e8af5ba8d5'
P=D/'T1183_HORIZON_RESIDUAL_PROTOCOL.md'
def freeze():
    assert sha(P)=='2435a5ddc2d26a845d73aa35975c6fb95233c7bd1f26d57ef13d536374889ad3'
    p=R/'t1182_visible_score'
    assert sha(p/'RECEIPT.sha256')=='93deb6ee5055bfaeaca9b59f86663ac71540dfd178c4ef5fe0b7e47598e3ea0c'
    pins={rel(p/'RECEIPT.sha256'):sha(p/'RECEIPT.sha256')}
    for path in [p/'RECEIPT.sha256',p/'SHA256.txt']:
        ctl.verify(pins)
        for s in path.read_text().splitlines():assert pins.setdefault(s[66:],s[:64])==s[:64]
    file=E/'t1183_register.py'
    pins[rel(file)]=sha(file)
    assert load(p/'LOCAL_READBACK.json')['status_after']==S0
    ids=set(map(tuple,load(p/'REGISTRATION.json')['retired']))
    for f in p.glob('*.json'):
        a=load(f)
        if a.get('ticks'):ids.add((a['pid'],a['ticks']))
    assert load(p/'RESULT.json')['training_authorized'] is False and rel(E/'t1165_compare.py') in pins
    for bank in ['t1175_progress','t1177_rear_projection','t1179_ego_score','t1182_visible_score']:
        for label in ('INDEPENDENT','MAIN'):assert rel(R/bank/(label+'.json')) in pins
    for bank in ['t1178_ego','t1181_visible_state']:
        for label in ('COLD','MAIN'):
            for suffix in ('5.json','5.npy','6.json'):assert rel(R/bank/(label+suffix)) in pins
    for label in ('COLD','CUDA'):assert rel(R/'t1176_goal_frame'/(label+'_FORECAST.json')) in pins
    return pins,ids,dict(prior=rel(p),fit=False,originals_unchanged=True)
if __name__=='__main__':
    launch('T1183','t1183_horizon_residual',P,S0,freeze,[["INDEPENDENT","t1183_cold.py"],["MAIN","t1183_main.py"],["RESULT","t1183_compare.py"]],dict(MiB=24,train_only=True,physics=0,policy_queries=0,arms=572,versions=2,points=401,steer=286,blocks=143))
