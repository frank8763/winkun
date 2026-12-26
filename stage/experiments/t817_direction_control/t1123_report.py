"""T1123 reporting. Derive stratified TRAIN counts from both saved reconstructions."""
from pathlib import Path
from statistics import median
from collections import Counter
import t1091_r1_exporter as x

O=x.RUNS/'t1123_entry'
S=x.RUNS/'t1111_early'


def span(v):
    a=list(v)
    return [min(a),median(a),max(a)] if a else None


def counts(rows,role):
    return sum(row[role] for row in rows)


def derive(records,cards):
    out={}
    for name,c in cards.items():
        b=records[name+'-B0']
        if b['hit']!=1:
            continue
        a=records[name+'-B4']
        f,r=a['first']
        assert r is not None and b['first'][1] is not None
        out[name]=dict(family=c['layout'],width=c['group'],speed=c['speed'],hit=a['hit'],
            no_hit=a['hit'] is None,aligned=a['aligned'],tail=a['observed_to_tail'],safe=a['full50'],
            breach=('F' if f else '')+('R' if r else ''),first_rear=f is None or r<f,
            front_mm=a['mins'][0],rear_mm=a['mins'][1],first_F=f,first_R=r,
            rear_t_ms=r*2,relative_ms=(r-400)*2,delay_ms=(r-b['first'][1])*2,
            before_meeting_ms=(a['meeting_step']-r)*2,front_lag_ms=2*(f-r) if f else None,
            joint_min=min(a['mins']),before_branch=r<=400,inside_short=400<r<=700)
    def block(rows):
        live=[r for r in rows if r['no_hit']]
        return dict(n=len(rows),families=len(set(q['family'] for q in rows)),
             rear=sum(r['hit']==1 for r in rows),front=sum(r['hit']==0 for r in rows),
             clear=len(live),safe=counts(rows,'safe'),first_rear=counts(rows,'first_rear'),
             aligned=counts(rows,'aligned'),tail=counts(rows,'tail'),
             all_observed_breach=dict(Counter(r['breach'] for r in rows)),
             no_hit_breach=dict(Counter(r['breach'] for r in live)),
             no_hit_early=counts(live,'inside_short'),no_hit_prefix=counts(live,'before_branch'),
             no_hit_stats={k:span(q[k] for q in live if q[k] is not None) for k in
               ['rear_t_ms','relative_ms','delay_ms','before_meeting_ms','front_lag_ms','front_mm','rear_mm','joint_min']},
             no_hit_front_s=span(q['first_F']/500 for q in live if q['first_F'] is not None),
             no_hit_behind_deficit_mm=span(50-q['rear_mm'] for q in live))
    summary={'all':block(list(out.values()))}
    for name,label in [('width',['narrow','wide']),('speed',[0,1])]:
        for value in label:
            summary[str(value)]=block([v for v in out.values() if v[name]==value])
    return dict(rows=out,summary=summary)


def main():
    g=x.Guard()
    old=x.read(O/'INDEPENDENT.json')
    q=Path(f"/proc/{old['pid']}/stat")
    assert not q.exists() or int(q.read_text().rsplit(')',1)[1].split()[19])!=old['ticks']
    assert old['events_sha']==x.sha(O/'EVENTS.json') and old['entry_sha']==x.sha(O/'ENTRY.json')
    cards=x.read(S/'REGISTRATION.json')['cards']
    raw=x.read(O/'EVENTS.json')['records']
    stats=derive(raw,cards)
    assert stats==derive(old['cold_records'],cards)
    assert stats['summary']['all']['n']==14
    for i in range(5):
        a=[raw[n+f'-B{i}'] for n in cards]
        assert len(a)==32
        gate=old['summary'][str(i)]
        assert sum(r['aligned'] for r in a)==gate['alignment']
        assert sum(r['observed_to_tail'] for r in a)==gate['tail']
        assert sum(r['full50'] for r in a)==gate['full50']
        assert [sum(r['hit']==j for r in a) for j in (0,1)]==gate['contacts']
    entry=x.read(O/'ENTRY.json')
    checks={}
    for name,prefix in [('TRAIN','T1109-'),('v1','T1122-'),('v2','T1122C-')]:
        batch=[v for k,v in entry['cards'].items() if k.startswith(prefix)]
        checks[name]=dict(n=len(batch),roles=counts(batch,'roles'),timing=counts(batch,'window'),
            accepted=counts(batch,'passed'),static_clear=sum(entry['static'][v['static_id']]['clear'] for v in batch),
            paired=sum(k.startswith(prefix) and v for k,v in old['pair_decisions'].items()),
            t_meet=span(r['times'][0] for r in batch))
    checks['wheel']=entry['static'][entry['cards']['wheel']['static_id']]['obstacles'][0]
    x.write(O/'SUMMARY.json',dict(controls=checks,arms=old['summary'],**stats,**x.BASE,**x.identity(),
            source=x.sha(O/'INDEPENDENT.json'),retrospective='T1111, TRAIN only',resources=g.stats()))
    print(stats['summary'])


if __name__=='__main__':
    with x.locked():
        main()
