"""Receipt-only recovery. Read the complete fields preceding the failed summary."""
import json
import math
import struct
from pathlib import Path
import t1091_r1_exporter as x

V=x.RUNS/'t1122_local_action_preflight_v2'
O=V/'geometry_audit'


def main(g):
    reg=x.read(O/'REGISTRATION.json')
    for name,h in reg['pins'].items():
        g.check()
        assert x.sha(x.ROOT/name)==h
    failed=O/'INDEPENDENT.json'
    err=x.read(O/'ERROR_COLD.json')
    start=x.read(O/'COLD_START.json')
    assert 'Object of type int64 is not JSON serializable' in err['trace']
    s=failed.read_text()
    assert s.endswith('"second_ahead": ') and s.count('\n  "summary": {')==1
    data=json.loads(s.split(',\n  "summary": {')[0]+'\n}')
    a=x.read(O/'ANALYTIC.json')
    assert data['analytic_sha']==x.sha(O/'ANALYTIC.json')
    assert data['pid']==start['pid']==err['pid']!=a['pid'] and err['ticks']==start['ticks']
    assert len(data['cards'])==data['static_forwards']==len(err['attempted'])==16
    assert set(data['cards'])==set(a['cards'])==set(err['attempted'])
    assert data['episodes']==data['physics']==data['actor_updates']==0
    assert data['chassis_max_error_mm']<=1e-6
    agg={}
    for v in (1,2):
        group=[]
        for name,q in data['cards'].items():
            z=a['cards'][name]
            if z['version']!=v:
                continue
            assert z['overlap']==q['chassis_contacts']==[u<0 for u in q['gap_mm']]
            assert all(abs(j-k)<=1e-6 for j,k in zip(z['gap_mm'],q['gap_mm']))
            for k in ['meet_s','second_x_mm','screen_mm']:
                assert abs(q[k]-z[k])<1e-9
            assert z['in_window']==q['in_window'] and z['closest_tick']==q['closest_tick']
            group.append(q)
        assert len(group)==8
        def span(vals):
            vals=list(vals)
            return [min(vals),max(vals)]
        agg[f'v{v}']=dict(n=len(group),
            role0_chassis_hit=sum(q['chassis_contacts'][0] for q in group),
            role1_chassis_hit=sum(q['chassis_contacts'][1] for q in group),
            role1_ahead=sum(q['second_x_mm']>0 for q in group),
            role1_dx_mm=span(q['second_x_mm'] for q in group),
            role1_gap_mm=span(q['gap_mm'][1] for q in group),
            both_box_50mm=sum(min(q['gap_mm'])>=50 for q in group),
            meeting_s=span(q['meet_s'] for q in group),
            meeting_in_window=sum(q['in_window'] for q in group),
            screen_mm=span(q['screen_mm'] for q in group),
            screen_last_tick=sum(q['closest_tick']==900 for q in group))
    sup=x.read(x.RUNS/'t1098_readout/preflight/support_contract.json')
    raw=x.read(V/'FAILURE_RECEIPT.json')['actions']
    dist=[min(math.dist(struct.unpack('<ff',struct.pack('<ff',*a0)),p) for p in sup['train_actions']) for a0 in raw]
    assert len(dist)==9 and all(abs(t-u)<1e-12 for t,u in zip(dist,a['support']['distances']))
    assert abs(sup['d_max']-data['radius'])<1e-12 and sum(t<=data['radius'] for t in dist)==a['support']['inside']
    ids=[]
    for f in (O/'ANALYTIC.json',O/'COLD_START.json',V/'FAILURE_RECEIPT.json',V/'INDEPENDENT_VERIFY.json'):
        q=x.read(f)
        p=Path('/proc')/str(q['pid'])/'stat'
        assert not p.exists() or int(p.read_text().rsplit(')',1)[1].split()[19])!=q['ticks']
        ids.append([q['pid'],q['ticks']])
    out=dict(status='PASS_STATIC_RECORDS_RECOVERED',cold_writer='FAILED_SUMMARY_SERIALIZATION',
        decision='STOP_BEFORE_PHYSICAL',cold_pid=data['pid'],cold_ticks=start['ticks'],
        cold_resources=data['resources'],static_forwards_original=data['static_forwards'],
        static_forwards_recovery=0,episodes=0,physics=0,summary=agg,records=data['cards'],
        chassis_error_mm=data['chassis_max_error_mm'],design_nearest_train=dist,d_max=data['radius'],
        preflight_distinct_from_actual_actor=True,prior_cards=a['prior_cards'],
        geometry_matches=sum(z['prior_geometry'] for z in a['cards'].values()),
        inputs={str(p.relative_to(x.ROOT)):x.sha(p) for p in [failed,O/'ERROR_COLD.json',O/'COLD_START.json',
            O/'ANALYTIC.json',O/'RECOVERY_AUTH.json',Path(__file__).resolve()]},
        exited=ids,resources=g.stats(),**x.BASE,**x.identity())
    x.write(O/'INDEPENDENT_RECOVERED.json',out)
    print(json.dumps([agg,out['geometry_matches'],ids],indent=2))


if __name__=='__main__':
    with x.locked():
        guard=x.Guard()
        auth=x.read(O/'RECOVERY_AUTH.json')
        for p,h in auth['pins'].items():
            assert x.sha(x.ROOT/p)==h
        main(guard)
