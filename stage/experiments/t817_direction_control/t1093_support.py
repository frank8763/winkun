"""Geometry at the intervention only. No policy target is used as a reference point."""
import json,math,statistics
import t1093_local as p
from t1093_local import x,O
def cross(a,b,c):
    return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])

def geometry(q,cloud):
    a=sorted(set(tuple(z) for z in cloud))
    def chain(L):
        out=[]
        for v in L:
            while len(out)>1 and cross(out[-2],out[-1],v)<=0:out.pop()
            out.append(v)
        return out
    hull=chain(a)[:-1]+chain(a[::-1])[:-1]
    m=min((cross(u,v,q)/math.dist(u,v) for u,v in zip(hull,hull[1:]+hull[:1])),default=None) if len(hull)>=3 else None
    return dict(n=len(a),distance=min((math.dist(q,v) for v in a),default=None),margin=m,
                inside=m is not None and m>1e-9)

def summary(cases):
    result={}
    for k in ('wide','local'):
        for mask in ('all','complete','known'):
            a={name:r[k][mask] for name,r in cases.items()}
            d=[v['distance'] for v in a.values() if v['distance'] is not None]
            m=[v['margin'] for v in a.values() if v['inside']]
            result[k+'_'+mask]=dict(covered=sum(v['inside'] for v in a.values()),denominator=len(a),
                complete_families=sum(all(v['inside'] for name,v in a.items() if name.startswith(f'G{i:02}')) for i in range(1,9)),
                insufficient=sum(v['margin'] is None for v in a.values()),available_distance=len(d),
                points=sum(v['n'] for v in a.values()),median_distance=statistics.median(d) if d else None,
                max_distance=max(d,default=None),median_interior_margin=statistics.median(m) if m else None,
                old_reference_exceeded=sum(t>.6510138466144655 for t in d),uncovered=[name for name,v in a.items() if not v['inside']])
    return result

def main():
    assert (O/'physical/END.json').exists() and not (O/'STOP').exists()
    reg=x.read(p.AUTH)
    assert reg['sources']==p.sources()
    g=x.Guard()
    cases={}
    assert geometry([0,0],[[1,1],[-1,1],[-1,-1],[1,-1]])['inside']
    assert not geometry([1,0],[[1,1],[-1,1],[-1,-1],[1,-1]])['inside']
    assert not geometry([0,0],[[1,1],[0,0],[-1,-1]])['inside']
    for i,name in enumerate(sorted(reg['cards'])):
        g.check(True)
        cmds=[]
        first=[]
        for b in range(9):
            f=O/'physical'/f'slot{i//2}'/f'{name}-B{b}'
            decisions=list(map(json.loads,(f/'decisions.jsonl').read_text().splitlines()))
            assert len(decisions)>=6
            pre=x.digest([d['frame'] for d in decisions[:6]])
            if b==0:prefix=pre
            assert prefix==pre
            t=decisions[5]
            assert t['k']==5 and t['frame']['step']==500 and all(d['command']['a']==d['query'] for j,d in enumerate(decisions) if j!=5)
            if not b:q=t['query']
            assert q==t['query']
            if b:assert p.draw(reg['cards'][name],b,t['frame']['previous'])==t['command']
            else:assert t['command']['a']==q
            cmds.append(t['command']['a'])
            first.append(x.read(f/'DONE.json')['rows'][0]['horizons'][-1])
        assert len(set(map(tuple,cmds)))==9
        case=dict(prefix=prefix,query=q,previous=t['frame']['previous'],history=t['observation_hash'])
        for k,bs in [('wide',range(1,5)),('local',range(5,9))]:
            case[k]={z:geometry(q,[cmds[b] for b in bs if z=='all' or (first[b]['full'] if z=='complete' else first[b]['y'] is not None)])
                     for z in ('all','complete','known')}
            case[k]['actions']=[cmds[b] for b in bs]
        cases[name]=case
    stats=summary(cases)
    x.write(O/'SUPPORT.json',dict(cases=cases,stats=stats,unique_histories=len({v['history'] for v in cases.values()}),
            all_local=stats['local_all']['covered']==32,resources=g.stats(),sources=x.sha(p.x.HERE/'t1093_support.py')))
    print(json.dumps(stats))
if __name__=='__main__':
    with x.locked():main()
