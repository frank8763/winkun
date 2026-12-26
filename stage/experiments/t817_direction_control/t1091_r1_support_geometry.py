"""Post hoc geometric diagnostic. No selection of bounds or change to registered gates."""
from itertools import combinations
from pathlib import Path
import json
import math
from t1091_r1_exporter import locked,Guard

O=Path(__file__).resolve().parents[3]/'stage/runs/t817_direction_control/t1091_r1_export_smoke_v1'
def cross(a,b,p):
    return (b[0]-a[0])*(p[1]-a[1])-(b[1]-a[1])*(p[0]-a[0])

def half(points):
    out=[]
    for a in points:
        while len(out)>=2 and cross(out[-2],out[-1],a)<=0:
            out.pop()
        out.append(a)
    return out[:-1]

def check():
    guard=Guard()
    assert json.loads((O/'audit/RESULT.json').read_text())['status']=='PASS_MEASUREMENT_AUDIT_ONLY'
    rows=[json.loads(s) for s in (O/'export/manifest.jsonl').read_text().splitlines()]
    pts=sorted(set(tuple(r['action_normalized']) for r in rows if r['window_complete'] and r['split']=='TRAIN'))
    polygon=half(pts)+half(pts[::-1])
    pairs=list(zip(polygon,polygon[1:]+polygon[:1]))
    area=sum(cross((0,0),a,b) for a,b in pairs)/2
    answers=[]
    for r in rows:
        if r['split']!='DEVELOPMENT':
            continue
        p=r['action_normalized']
        inside=all(cross(a,b,p)>=-1e-12 for a,b in pairs)
        # Independent membership check by covering triangles and absolute subareas.
        alt=any(abs(abs(cross(a,b,p))+abs(cross(b,d,p))+abs(cross(d,a,p))-abs(cross(a,b,d)))<=1e-12
                for a,b,d in combinations(pts,3) if abs(cross(a,b,d))>1e-10)
        assert alt==inside
        answers.append(dict(row=r['row_hash'],complete=r['window_complete'],inside=inside,
                            nearest=min(math.dist(p,q) for q in pts)))
    result=dict(type='POST_HOC_DESCRIPTION_ONLY',modified_gate=False,polygon=polygon,area=area,
             fraction_of_sampling_rectangle=area/((.76-.08)*1.92),development=len(answers),
             inside=sum(r['inside'] for r in answers),outside=sum(not r['inside'] for r in answers),
             complete=sum(r['complete'] for r in answers),
             complete_outside=sum(r['complete'] and not r['inside'] for r in answers),
             queries=answers,guard=guard.stats(),physics_steps=0,actor_updates=0)
    with (O/'audit/SUPPORT_GEOMETRY.json').open('x') as f:
        json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False)
    print({k:v for k,v in result.items() if k!='queries'})

if __name__=='__main__':
    with locked():
        check()
