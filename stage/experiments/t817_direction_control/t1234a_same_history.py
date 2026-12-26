"""No model inference. Compare counterfactual actions sharing exactly the same six packets."""
from t1178_control import *
from t1165_compare import match
import itertools
B=R/'t1234_train_two_windows'
V=R/'t1215_translation/REGISTRATION.json'
DOC=D/'T1234A_SAME_HISTORY.md'
PRIOR='5050c17bbedfa60da150e0673a5abf5c189ebb3a8379890dd2be19bf6c5fe42f'
def freeze():
    assert sha(B/'RECEIPT.sha256')=='bd70393aa573b191d59ab88936c1058b9b0e1e166129a67b7471039140e02895'
    pins={rel(B/'RECEIPT.sha256'):sha(B/'RECEIPT.sha256')}
    pins.update({s[66:]:s[:64] for s in (B/'RECEIPT.sha256').read_text().splitlines()})
    verify(pins)
    ledger={s[66:]:s[:64] for s in (B/'SHA256.txt').read_text().splitlines()}
    pins.update({k:v for k,v in ledger.items() if (ROOT/k).parent==B})
    pins[rel(V)]='d985012569dc3205a3a4f8ba9a6efb9475ed1b43383d9faf906714e4e6bb3163'
    for f in [E/'t1165_compare.py',E/'t1162_control.py']:pins[rel(f)]=sha(f)
    verify(pins)
    reg=load(B/'REGISTRATION.json')
    ids=set(map(tuple,reg['retired']))
    for f in [B/'REGISTRATION.json',B/'CLOSEOUT.json',B/'LOCAL_READBACK.json',*B.glob('*_IDENTITY.json')]:
        v=load(f);ids.add((v['pid'],v['ticks']))
    grid=load(V)['source']['blocks']
    assert len(grid)==143 and sorted(itertools.chain.from_iterable(grid.values()))==reg['source']['groups']['grid']
    return pins,ids,dict(groups=reg['source']['groups'],blocks=grid)
def scalar(p,y,src):
    def early(k):return p[k]['permit'][0]
    def joint(k):return all(p[k]['permit'])
    def nohit(k):return not (p[k]['early'] or p[k]['late'])
    out={};excluded=set();missed=set()
    for k in p:
        if early(k) and not joint(k):excluded.add(p[k]['ids'][0])
        if y[k]['tail'] and y[k]['tail'][2]==2 and p[k]['late']!=2:missed.add(p[k]['ids'][0])
    sets={**src['groups'],'all':list(p),'near':[k for k in p if early(k)]}
    for name,keys in sets.items():
        g={}
        for k in keys:g.setdefault(p[k]['ids'][0],[]).append(k)
        info={}
        for h,arms in g.items():
            assert len({x.split('-B')[0] for x in arms})==1
            gaps=[min(y[k]['run'][3]) for k in arms]
            info[h]=[len(arms),sum(y[k]['run'][5] for k in arms),min(gaps),max(gaps)]
        pairs=list(itertools.chain.from_iterable(itertools.combinations(l,2) for l in g.values()))
        out[name]=dict(groups=info)
        for scope in (['all','steer','drive','both'] if name=='grid' else ['all']):
            sub=pairs
            if scope!='all':
                sub=[]
                for four in src['blocks'].values():
                    for a,b in itertools.combinations(four,2):
                        u,v=p[a]['action'],p[b]['action']
                        assert p[a]['ids'][0]==p[b]['ids'][0] and u!=v
                        if scope==('steer' if u[0]==v[0] else 'drive' if u[1]==v[1] else 'both'):sub.append((a,b))
            obj=out[name][scope]={}
            for label,field,guess in [('near50','run',early),('joint50','run',joint),('clear','whole',nohit),('later','tail',nohit)]:
                def outcome(k):
                    z=y[k][field]
                    if z is None:return None
                    return bool(z[5]) if field=='run' else z[2]==0
                mixed=set();fams=set();n=rev=ok=wrong=0
                for a,b in sub:
                    e,f=outcome(a),outcome(b)
                    if e is None or f is None:continue
                    n+=1
                    if e!=f:
                        rev+=1;mixed.add(p[a]['ids'][0]);fams.add(a.split('-V')[0])
                        ok+=guess(a)==e and guess(b)==f
                    elif guess(a)!=guess(b):wrong+=1
                obj[label]=[n,len(mixed),len(fams),rev,ok,wrong]
    return dict(table=out,excluded_histories=len(excluded),missed_histories=len(missed))
def batch(p,y,src):
    import torch as t
    t.set_num_threads(1)
    def tensor(a):return t.as_tensor(a,device='cuda',dtype=t.float64)
    def size(mask):return int(mask.sum())
    allkeys=sorted(p)
    excl=set();miss=set()
    for k,r in p.items():
        if r['permit']==[True,False]:excl.add(k.rsplit('-B',1)[0])
        if y[k]['end']=='collision' and y[k]['step']>800 and y[k]['whole'][2]==2 and not r['late']==2:miss.add(k.rsplit('-B',1)[0])
    which={k:i for i,block in enumerate(src['blocks'].values()) for k in block}
    out={}
    for name,keys in {**src['groups'],'all':allkeys,'near':[k for k in allkeys if p[k]['permit'][0]]}.items():
        health()
        starts=sorted(set(k.rsplit('-B',1)[0] for k in keys))
        hist=tensor([starts.index(k.rsplit('-B',1)[0]) for k in keys])
        gaps=tensor([y[k]['run'][3] for k in keys]).amin(1)
        safe=gaps>=50
        assert all(y[k]['run'][5]>=0 and y[k]['whole'][2]>=0 for k in keys)
        info={}
        for i in range(len(starts)):
            f=hist==i
            sig,={p[keys[j]]['ids'][0] for j in t.where(f)[0].tolist()}
            assert sig not in info
            info[sig]=[size(f),size(f&safe),float(gaps[f].min()),float(gaps[f].max())]
        out[name]=dict(groups=info)
        same=t.triu(hist[:,None]==hist[None,:],diagonal=1)
        masks={'all':same}
        if name=='grid':
            b=tensor([which[k] for k in keys])
            a=tensor([p[k]['action'] for k in keys])
            inside=same&(b[:,None]==b[None,:])
            d,s=(a[:,None,:]!=a[None,:,:]).unbind(2)
            masks.update(steer=inside&~d&s,drive=inside&d&~s,both=inside&d&s)
        ok=tensor([p[k]['permit'] for k in keys]).bool()
        no=tensor([[p[k]['early'],p[k]['late']] for k in keys]).amax(1)==0
        survived=tensor([y[k]['step'] for k in keys])>800
        actual=tensor([y[k]['whole'][2] for k in keys])==0
        for label,m in masks.items():
            obj=out[name][label]={}
            for target,true,est in [('near50',safe,ok[:,0]),('joint50',safe,ok.all(1)),('clear',actual,no),('later',actual,no)]:
                allowed=m if target!='later' else m&survived[:,None]&survived[None,:]
                rev=allowed&(true[:,None]!=true[None,:])
                right=est==true
                wrong=(allowed&~rev)&(est[:,None]!=est[None,:])
                active=t.unique(hist[rev.any(1)]).long().tolist()
                obj[target]=[size(allowed),len(active),len({starts[j][:-3] for j in active}),size(rev),size(rev&right[:,None]&right[None,:]),size(wrong)]
    return dict(table=out,excluded_histories=len(excl),missed_histories=len(miss))
def main():
    role=os.getenv('STAGE_ROLE')
    if not role:
        dispatch=[[m,'t1234a_same_history.py'] for m in ['SEAL','INDEPENDENT','MAIN','RESULT']]
        return launch('T1234A','t1234a_same_history',DOC,PRIOR,freeze,dispatch,dict(MiB=32,seen=True,updates=0))
    out=start(role)
    if role=='SEAL':
        z=load(B/'SEAL.json')
        assert z['unique_inputs']==1528 and z['histories']==72 and not z['labels_read']
        verify(z['snapshot'])
        assert z['wall_ns']<load(B/'INDEPENDENT_START.json')['wall_ns']
        finish(out,role,'ARCHIVE_CHECKED',source_seal=sha(B/'SEAL.json'))
    elif role in ('INDEPENDENT','MAIN'):
        assert load(out/'SEAL.json')['source_seal']==sha(B/'SEAL.json')
        cold=role=='INDEPENDENT'
        p=load(B/('FORECAST.json' if cold else 'MAIN_FORECAST.json'))['rows']
        y=load(B/(role+'.json'))['findings']['rows']
        assert p.keys()==y.keys() and len(y)==1528
        result=(scalar if cold else batch)(p,y,load(out/'REGISTRATION.json')['source'])
        finish(out,role,'PAIR_COUNTS',findings=result)
    else:
        assert role=='RESULT'
        stat=dict(exact=0,numeric=0,max_error=0.)
        a,b=[load(out/(f+'.json'))['findings'] for f in ('INDEPENDENT','MAIN')]
        match(a,b,stat)
        stats={k:{'histories':len(v['groups']),**{s:r for s,r in v.items() if s!='groups'}} for k,v in a['table'].items()}
        finish(out,role,'AGREED_TRAIN_ONLY',table=stats,agreement=stat,excluded_histories=a['excluded_histories'],
               missed_histories=a['missed_histories'],training_authorized=False)
if __name__=='__main__':main()
