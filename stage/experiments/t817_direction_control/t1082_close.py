"""Verify the paper numbers, S9, and all linked originals without new fits."""
import fcntl,re,time,zipfile
from pathlib import Path
import numpy as np
from t1082_paper import a,b,c,R,P,E,CN,EN,ZIP,FIG,guard,verify,read,write,compare,t,_sha
from t1071_reader import _retired
SEAL=P/'LOCAL_READBACK.json'
def refs(after):
    n=0
    for path in [CN,EN]:
        for link in re.findall(r'\]\(([^)]+)\)',path.read_text()):
            if link.startswith('https://'):continue
            f=(path.parent/link).resolve()
            assert f.is_relative_to(R.parents[2])
            assert (f==SEAL and not after) or f.is_file() and f.stat().st_size>0
            n+=1
    return n
def tables():
    cn=CN.read_text();en=EN.read_text()
    info=read(a.OUT/'audit/RESULT.json')
    assert sum(info['gates'].values())==11 and len(info['gates'])==22
    tab=info['metrics']['all']['table']
    def line(*z):
        return '|'+''.join((f'{q:.3f}' if isinstance(q,float) else str(q))+'|' for q in z)
    for k,v in tab.items():
        p=v['periods']
        e=[p[j]['err'] for j in ('full','late','within')]
        h=[p[j]['direction'] for j in ('late','within')]
        assert line(k,v['point'],v['mean'],*e,v['front'],*h) in cn
        assert line(v['point'],*e,*h) in en
    for k in ('1048','1051','1054'):
        v=info['metrics'][k]['table']
        q=v['Multi']['periods']['full']
        assert f"|T{k}|{q['zero']:.6f}|{v['old']['periods']['full']['err']:.6f}|{q['err']:.6f}|否|" in cn
    for k in ('D','W','C','X'):
        p=info['proxy']['all'];z=p['Direct'][k]['late']
        assert line(*[p[n][k]['step']['point'] for n in ('Mean','Masked','Direct')],z['zero'],z['response'],z['amplitude'],z['hit']) in cn
    short=read(b.OUT/'audit/RESULT.json')
    for j,ds in short['dev'].items():
        v=ds['metrics'];q=v['Multi']['future']
        assert line(v['Original']['future']['response'],q['zero'],v['Direct']['future']['response'],q['response'],
            f"{q['hit']}/{q['n']}",f"{q['gain']} / {q['loss']}",v['Reset']['end']['response'],v['Multi']['end']['response']) in cn
        assert q['ties']==0
    late=read(b.OUT/'revisitqr/RESULT.json');cases=read(c.OUT/'prefixqr/RESULT.json')
    rev=read(a.OUT/'revisitqr/RESULT.json');old=read(a.F/'revisitqr/RESULT.json')
    dev=read(a.OUT/'solveqr/RESULT.json')['rows']
    assert all(v['old']['adjusted'][1]==v['Multi']['adjusted'][1] for v in dev)
    for tag,ids in [('T1071',[1,3,9,11,23,32,36,38,48,60]),('T1073',[5,7])]:
        for i in range(64):
            assert old[tag]['rows'][i]['P']['adjusted'][1]==rev[tag]['rows'][i]['Multi']['adjusted'][1]
        for i in ids:
            z=cases[tag][i]
            assert line(f'{tag} L{i:02d}',z['observed']['whole_mm'],1000*old[tag]['rows'][i]['P']['adjusted'][0],
                    z['early']['mm'][0],*[late[tag][j]['rows'][i]['Multi']['score'][0]*1000 for j in ('6','9','11')],
                    z['early']['mm'][1],z['early']['mm'][-1]) in cn
    assert late['T1071']['records'][36]['first']==2834
    assert all(v['observed']['steps']>5000 for group in cases.values() for v in group)
    def diff(x):return np.array([x[i+2]-x[i] for i in range(192) if i%4<2])
    y=diff(1000*np.asarray([v['target'] for v in dev]))
    def contrast(k):return diff(np.array([v[k]['lon'][:12] for v in dev])*1000)
    def count(k,method):
        if method==0:
            d=(contrast('Multi')-y)**2-(contrast(k)-y)**2
            pair=d.mean(1);fam=pair.reshape(24,4).mean(1)
            omit=(fam.sum()-fam)/23
        else:
            pair=np.array([np.dot(p-t,p-t)-np.dot(q-t,q-t) for p,q,t in zip(contrast('Multi'),contrast(k),y,strict=True)])
            fam=np.array([sum(pair[l:l+4]) for l in range(0,96,4)])
            omit=np.array([sum(np.delete(fam,i)) for i in range(24)])
        return [int((u<0).sum()) for u in (pair,fam,omit)]
    wins={}
    for k in ('old','P','Direct','NoAux','Wheel','Blind','Whole'):
        wins[k]=count(k,0);assert wins[k]==count(k,1)
    assert wins['Direct']==[59,15,24] and wins['old'][2]==0 and wins['Wheel'][1]==11 and wins['Blind'][1]==8
    return wins

def main():
    guard()
    record=read(P/'START_REPORT.json')
    assert _retired(record['pid'],record['ticks']) and record['inputs']==verify()
    assert record['script']==_sha(E/'t1082_paper.py') and record['replay']==_sha(E/'t1082_reproduce.py')
    q=read(P/'REPLAY.json')
    assert _sha(ZIP)==q['archive'] and _sha(FIG)==q['figure'] and compare(q['tables'])==59
    with zipfile.ZipFile(ZIP) as f:assert not f.testzip()
    n=refs(False);wins=tables()
    print('checked',n,'links',wins)
    if sys.argv[1]=='dry':return
    assert sys.argv[1]=='seal' and time.time_ns()-record['ns']<900*10**9
    write(P/'TABLES.json',dict(links=n,early_tables=True,unchanged_A=320,posthoc_pair_family_omit_wins=wins,
          replay_checks=59,actor_updates=0,remote=False,ns=time.time_ns()))
    files=[CN,EN,FIG,ZIP,E/'t1082_paper.py',E/'t1082_reproduce.py',Path(__file__).resolve(),
           *[m.OUT/'LOCAL_READBACK.json' for m in (a,b,c)],*sorted(f for f in P.iterdir() if f.is_file())]
    assert sum(f.stat().st_size for f in files)<15*2**20
    t.receipt(files,SEAL)
    assert refs(True)==n
    print('PASS',len(files),read(SEAL)['bytes'],_sha(SEAL))
if __name__=='__main__':
    import sys
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not SEAL.exists();main()
