"""Post-seal audit. The legacy forecast and fixture entry points are never called."""
from t1178_control import *
from t1165_compare import match
import ast, itertools, math
T=R/'t1215_translation'
DOC=D/'T1216_CORRECTION_PROTOCOL.md'
STATUS='c1bc9cc444d9a6926dbd3cf83ed652d6023585c4202245a9e3ab783edbf38ba3'
B='T1097-F0062-V1:31'
N=['T1097-F0023-V1-B1021','T1097-F0023-V1-B1150']
def ancestry(p,receipt):
    pins={rel(p/'RECEIPT.sha256'):receipt}
    for f in ['RECEIPT.sha256','SHA256.txt']:
        verify(pins)
        for s in (p/f).read_text().splitlines():assert pins.setdefault(s[66:],s[:64])==s[:64]
    verify(pins)
    reg=load(p/'REGISTRATION.json');ids=set(map(tuple,reg['retired']))
    for x in [reg,load(p/'CLOSEOUT.json'),load(p/'LOCAL_READBACK.json'),*[load(y) for y in p.glob('*_IDENTITY.json')]]:
        ids.add((x['pid'],x['ticks']))
    retire(ids)
    return pins,ids,reg['source']
def freeze():
    assert sha(DOC)=='2aff410c4cb6c13fdf16b65260b29bb0b5342f01481beccfed167b71a9491b02'
    return ancestry(T,'d9c58adeef8f35c041434691ef751d0c3f3ce30e88965d4a969d6e06ca65a448')
def fixture_steps():
    root=ast.parse((E/'t1215_fixture.py').read_text())
    loop,=[n for n in ast.walk(root) if isinstance(n,ast.For) and ast.unparse(n.target)=='k']
    paths=[n for n in ast.walk(loop) if isinstance(n,ast.For) and ast.unparse(n.target)=='ind']
    calc,=[p for p in paths if 'pool.submit(integrate,' in ast.unparse(p)]
    assert len(paths)==2 and ast.unparse(loop).count('pool.submit(integrate,')==1
    assert '*(9-k)' in (E/'t1215_fixture.py').read_text()
    f,=[n for n in ast.parse((E/'t1215_predict.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='integrate']
    code=ast.unparse(f)
    grid,=[n for n in ast.walk(f) if isinstance(n,ast.Call) and ast.unparse(n.func)=='itertools.product']
    nodes=math.prod(len(ast.literal_eval(a)) for a in grid.args)
    assert 'L = (9 - k) * 100' in code and 'np.tile(xx, (9, 1))' in code and nodes==9
    return [sum(nodes*(9-k)*100 for _ in ast.literal_eval(calc.iter)) for k in ast.literal_eval(loop.iter)]
def independent(a,b,blocks):
    z=load(R/'t1212_train_first_alert/INDEPENDENT.json')['findings']['terminal']
    clock=load(R/'t1194_four_arm_clock/INDEPENDENT.json')['findings']['arms']
    old=load(R/'t1196_remainder_event/INDEPENDENT.json')['findings']['pairs']
    def vote(r,h):
        hits=sorted(min(x or 999,y or 999) for x,y in r['members'])
        return [sum(t<=h for t in hits),hits[4] if hits[4]<=h else 0]
    risk={}; values={};pairs={};progress=[]
    for n,r in a.items():
        y=z[n];u=clock[n];row=u['rows'][0]
        risk[n]=[y[2],y[1],y[3],vote(r,300),vote(r,400),vote(b[n],300),[1000.*p[-1] for p in r['last']]]
        assert u['clock'][0]==y[1]-500 and abs(math.fsum(u['ten'])-y[6])<=1e-9
        values[n]=[math.fsum(row[:2]),math.fsum(row[2:10]),y[6]-u['ten'][0],y[6],u['ten'][5],
                   r['head'],r['tail'],math.fsum(r['ten'][1:]),math.fsum(r['ten']),r['ten'][5],y[1]-500,r['L'],*r['member_P']]
    for g,ns in blocks.items():
        for i,j in itertools.combinations(range(4),2):
            k=g+':'+str(i)+str(j);u=old[k]
            v=[float(y-x) for x,y in zip(values[ns[i]],values[ns[j]],strict=True)]
            assert abs(v[3]-u['G'])<1e-9
            ok=lambda x:bool(abs(v[3])>1e-10 and abs(x)>1e-10 and x*v[3]>0)
            before=ok(u['q'][3])
            if not before and max(range(4),key=lambda l:abs(u['terms'][[0,1,3,5][l]]-u['truth'][l]))==0:progress.append(k)
            err=[v[5+l]-v[l] for l in range(3)]
            repair=[ok(v[8]-x) for x in [err[0],err[1],err[0]+err[1],err[2]]]
            candidates=[p+v[7] for p in v[12:]]
            pairs[k]=[before,ok(v[8]),v[:12],err,repair,sum(map(ok,candidates)),[min(candidates),max(candidates)]]
    return fixture_steps(),risk,pairs,sorted(progress)
def main_route(p,q,blocks):
    import torch as t
    z=load(T/'MAIN.json')['findings']
    a,b=p['arms'],q['arms']
    risk={n:[v['event'],v['end'],v['below50'],*[[x['front']+x['rear'],x['first']] for x in
        [a[n]['h300'],a[n]['h400'],b[n]['h300']]],v['5']['last_rear_mm']] for n,v in z['risk'].items()}
    keys=sorted(z['pairs']);data=[];pairs={}
    for k in keys:
        u=z['pairs'][k];g,s=k.rsplit(':',1);lo,hi=[blocks[g][int(j)] for j in s]
        def part(v):return [v[10],v[11],v[-1]-v[0],v[-1],v[5]]
        data.append(part(u['truth'])+part(u['pred'])+[risk[hi][1]-risk[lo][1],a[hi]['L']-a[lo]['L']]+
                    a[hi]['member_P']+a[lo]['member_P'])
    d=t.tensor(data,device='cuda',dtype=t.float64)
    e=d[:,5:8]-d[:,:3];tr=d[:,3:4];pred=d[:,8:9]
    def ok(x):return ((tr>1e-10)&(x>1e-10))|((tr< -1e-10)&(x< -1e-10))
    fixes=ok(pred-e@d.new_tensor([[1,0,1,0],[0,1,1,0],[0,0,0,1]]))
    c=d[:,12:21]-d[:,21:]+d[:,7:8]
    for k,v,err,fix,count,span in zip(keys,d[:,:12].tolist(),e.tolist(),fixes.tolist(),ok(c).sum(1).tolist(),
            t.stack([c.amin(1),c.amax(1)],1).tolist(),strict=True):
        u=z['pairs'][k];pairs[k]=[u['before'],u['correct'],v,err,fix,count,span]
    steps=[]
    for j in '56':
        docs=[load(T/(r+j+'.json')) for r in ['COLD','MAIN']]
        assert all(x['internal_steps']%len(x['pred']['arms'])==0 for x in docs)
        steps.append(sum(x['internal_steps']//len(x['pred']['arms']) for x in docs))
    return steps,risk,pairs,sorted(z['progress35'])
def summarize(steps,risk,pairs,progress):
    assert len(risk)==572 and len(pairs)==858 and len(progress)==35
    neg=[k for k,x in risk.items() if x[0]=='none']
    fp=[sorted(n for n in neg if risk[n][j][1]) for j in (3,4,5)]
    assert len(neg)==379
    wrong={k for k,v in pairs.items() if not v[1]}
    rest=wrong.intersection(progress);loss={k for k in wrong if pairs[k][0]}
    groups={}
    for label,keys in [('remaining',rest),('lost',loss),('other',wrong-rest-loss)]:
        rows=[pairs[k] for k in keys]
        groups[label]=dict(keys=sorted(keys),n=len(keys),repairs=[sum(u[4][i] for u in rows) for i in range(4)],
            duration_mismatch=sum(u[2][10]!=u[2][11] for u in rows),
            convex_impossible=sum(u[5]==0 for u in rows),all_members_correct=sum(u[5]==9 for u in rows),
            dominant=[sum(max(range(3),key=lambda j:abs(u[3][j]))==i for u in rows) for i in range(3)])
    h,l=[pairs[B+':'+s][2] for s in ('23','01')]
    return dict(steps=steps,negatives=len(neg),fp=fp,risk=risk,pairs=pairs,progress=progress,groups=groups,
                correct=len(pairs)-len(wrong),high=h,interaction=[x-y for x,y in zip(h,l)])
def run(role):
    out=start(role)
    if role=='SEAL':
        check=load(T/'CHECK.json');verify(check['snapshot'])
        assert check['status']=='BOTH_LOCKED' and not check['labels_read']
        return finish(out,role,'ORIGINAL_PREDICTIONS_LOCKED',snapshot=check['snapshot'],labels_read=False)
    seal=load(out/'SEAL.json');verify(seal['snapshot'])
    if role=='RESULT':
        x,y=[load(out/(s+'.json')) for s in ['INDEPENDENT','MAIN']]
        assert x['wall_ns']<load(out/'MAIN_START.json')['wall_ns']
        stat=dict(exact=0,numeric=0,max_error=0.)
        match(x['findings'],y['findings'],stat);v=y['findings']
        assert sum(v['steps'])==load(D/'T1215_SYNTHETIC.json')['steps']==load(T/'REGISTRATION.json')['details']['synthetic_steps']
        focus=set(N+load(out/'REGISTRATION.json')['source']['blocks'][B]+[n for n,r in v['risk'].items() if r[0]=='rear' and r[1]==900])
        return finish(out,role,'AUDITED_ARCHIVE_ONLY',agreement=stat,focus={n:v['risk'][n] for n in sorted(focus)},
            summary={k:r for k,r in v.items() if k not in ('pairs','risk')},blind=False,
            fixture_evidence='static reconstruction, no runtime profiler',training_authorized=False)
    ind=role=='INDEPENDENT'
    assert (not (out/'MAIN_START.json').exists()) if ind else (out/'INDEPENDENT.json').exists()
    p,q=[load(T/(('COLD' if ind else 'MAIN')+k+'.json'))['pred'] for k in '56']
    blocks=load(out/'REGISTRATION.json')['source']['blocks']
    findings=summarize(*(independent(p['arms'],q['arms'],blocks) if ind else main_route(p,q,blocks)))
    finish(out,role,'AUDITED',findings=findings,read_other=False)
if __name__=='__main__':
    if os.environ.get('STAGE_ROLE'):run(os.environ['STAGE_ROLE'])
    else:launch('T1216','t1216_correction',DOC,STATUS,freeze,[[s,'t1216_correction.py'] for s in
        'SEAL INDEPENDENT MAIN RESULT'.split()],dict(MiB=64,seconds=600,steps=0,blind=False,training_authorized=False))
