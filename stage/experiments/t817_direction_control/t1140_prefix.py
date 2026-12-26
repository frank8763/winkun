"""Fixed-window secondary check. No trace decoding or model access."""
from t1140_continue import x,O,E,D,rel,verify,get,retired,run,BASE,check
import sys,itertools
from collections import Counter,defaultdict
def plan(g,stack):
    retired(get('INDEPENDENT'))
    assert x.sha(O/'INDEPENDENT.json')=='8bd6193aca1327fe0035665fa518d3d531b69133813c73d9636c62c4cb16a37e'
    files=[O/'INDEPENDENT.json',O/'CASES.json',O/'RESULT.json',D/'T1140_PREFIX_NOTE.md',E/'t1140_prefix.py',E/'t1140_prefix_audit.py']
    x.write(O/'PREFIX_PLAN.json',dict(seconds=120,rows=648,pairs=2592,pins={rel(f):x.sha(f) for f in files},**x.identity(),**BASE))
def duration(j,n):
    if j and j<=500 or not j and n<800:return None
    return min(300,j-501) if j else 300
def sign(d):return int(d>1e-10)-int(d< -1e-10)
def draw(g,stack):
    p=get('PREFIX_PLAN');retired(p);verify(p['pins'],g)
    x.write(O/'PREFIX_START.json',dict(plan=x.sha(O/'PREFIX_PLAN.json'),**x.identity(),**BASE))
    assert [duration(i,900) for i in [500,501,800,801,None]]==[None,0,299,300,300] and duration(None,799)==None
    a=get('CASES')['trajectories'];u={};full={};lead=[];table={};s=defaultdict(Counter)
    for k,v in a.items():
        j,c=v['first'][2:];u[k]=duration(j,v['n']);assert u[k]!=None
        if v['end']=='rear':lead.append(v['warning'][3][2])
        for h,code in enumerate(v['marks'],5):
            ok=code[3]=='1' and v['n']>=100*h+300
            assert ok==(c==100*h+300)
            if ok:full[k]=[h,c]
    for root in sorted({k[:-3] for k in a}):
        check(g);ids=[root+'-B'+str(i) for i in range(9)]
        spans=[u[k] for k in ids];js=[a[k]['first'][2] or 901 for k in ids];cs=[int(bool(a[k]['first'][3])) for k in ids]
        assert len(set(j==901 for j in js))==1
        table[root]=dict(U=spans,span=max(spans)-min(spans),levels=[len(set(f)) for f in ([int(j<=800) for j in js],spans,cs,[j==901 for j in js])])
        groups=['all','all_safe' if js[0]==901 else 'all_breach']+(['base_rear'] if a[ids[0]]['end']=='rear' else [])
        for name in groups+['local','wide']:
            ii=[0,5,6,7,8] if name=='local' else list(range(5)) if name=='wide' else list(range(9))
            z=s[name];z['starts']+=1;z['changed']+=int(len({spans[t] for t in ii})>1)
            z['binary']+=int(len({spans[t]<300 for t in ii})>1)
        for i,j in itertools.combinations(range(9),2):
            extra=['local'] if i in (0,5,6,7) and j>=5 else ['wide'] if j<=4 else []
            q=Counter(pairs=1)
            if spans[i]!=spans[j]:
                q['diff']+=1
                q['G'+str(sign(a[ids[i]]['G']-a[ids[j]]['G'])*sign(spans[i]-spans[j]))]+=1
                if cs[i]==cs[j]:q['same_end_diff']+=1
            if cs[i]!=cs[j]:
                hit,ok=(i,j) if cs[i] else (j,i)
                for name,d in [('U',spans[ok]-spans[hit]),('J',js[ok]-js[hit]),('binary_order',int(js[hit]<=800)-int(js[ok]<=800))]:
                    q[name+str(sign(d))]+=1
            for label in groups+extra:s[label].update(q)
    assert len(lead)==230 and len(table)==72 and s['all']['pairs']==2592
    x.write(O/'PREFIX.json',dict(start=x.sha(O/'PREFIX_START.json'),table=table,contacts=full,stats=s,lead=[min(lead),max(lead)],
        gate=s['all']['U1']==28,resources=g.stats(),**x.identity(),**BASE))
    print('secondary',s['all'],len(full))
if __name__=='__main__':run({'plan':plan,'draw':draw}[sys.argv[1]])
