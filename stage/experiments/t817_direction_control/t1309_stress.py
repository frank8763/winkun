"""After the double seal: stress evaluation and historical strata. No rollout."""
from t1309_intervals import *
from t1308_cover import M
import itertools
F=R/'t1307_action_graph'
TRIALS={'one':760,'two':288420,'action':381,'origin':32,'origins':496,'onefull':32,'twofull':496,'cross':23560,'mirror':2,'past':1}
def history(out,cold,z):
    files=load(out/'REGISTRATION.json')['source']['prefixes']
    assert z['clocks'].keys()==files.keys()
    data={}
    if cold:
        for ep,relpath in files.items():
            path=(ROOT/relpath).with_name('DONE.json')
            row=load(path)
            assert row['name']+'-B0'==ep and row['b']==0
            k,=[v for v in row['rows'] if v['k']==6]
            w,=[v for v in k['horizons'] if v['h']==300]
            n=row['steps'];kind=row['status']
            assert k['step']==600 and w['n']==n-600 and w['full']==(n==900 and kind!='missing')
            assert w['y']==(1 if kind=='collision' else 0 if n==900 else None)
            data[ep]=[n,kind,w['n'],w['full'],sha(path)]
    else:
        for line in M.open('r'):
            if '"split":"TRAIN"' not in line or '"decision_index":6,' not in line:continue
            ep=select(line,'episode_id')
            if ep not in files:continue
            assert ep not in data and select(line,'observation_hash')==z['clocks'][ep]
            assert select(line,'sensor_steps')==[100,200,300,400,500,600]
            key=str(Path(files[ep]).with_name('DONE.json'))
            h=select(line,'source')[key];lb=select(line,'label')
            n=lb['observed_steps'];status=lb['end']
            assert lb['end_step']==600+n and lb['full']==(n==300 and status!='missing')
            data[ep]=[lb['end_step'],status,n,lb['full'],h]
    assert len(data)==32 and all(600<k<=900 and status in ('collision','arrival','offroad','timeout','running') for k,status,_,_,_ in data.values())
    return data
def cohort(cold,names):
    rows=load(F/('INDEPENDENT.json' if cold else 'MAIN.json'))['findings']['rows']
    assert len(rows)==960
    keys=sorted(k for k,v in rows.items() if v['original'] and v['k']==6)
    assert keys==names
    groups={'all':keys};old=[];new=[];absent=[];conflict=[];ordered=[]
    for k in keys:
        v=rows[k];f=v['flags']
        if cold:
            protect=f['protect_estimable'];gain=f['gain_estimable']
        else:
            protect=f['estimable'] and v['sign']==-1;gain=f['estimable'] and v['sign']==1
        if protect:old.append(k)
        if gain:new.append(k)
        if not f['estimable']:absent.append(k)
        if f['conflict_est']:conflict.append(k)
        if f['ordered_est']:ordered.append(k)
    assert len(old)==4 and len(new)==9
    groups.update(protect=old,gain=new,focus=sorted(old+new))
    return groups,dict(unavailable=absent,conflicts=conflict,ordered=ordered)
def flags_set(o,p,plan,short):
    # One owner of each mirror is guaranteed at every relevant atom.
    families={plan[j][0] for j in p};both=families|set(o)
    assert len(both)>=2
    if len(both)>2:return [('past',0)] if not o and families<=short else []
    a,b=sorted(both);hits=[('twofull',a,b)]
    if not o:
        hits.append(('origins',a,b))
        if len(p)==2:hits.append(('two',*p))
        coords={plan[j][1] for j in p}
        if len(coords)==1:hits.append(('action',min(coords)))
        if families<=short:hits.append(('past',0))
    for removed in (a,b):
        if set(o)-{removed}:continue
        extras=[j for j in p if plan[j][0]!=removed]
        if len(extras)==1:hits.append(('cross',removed,extras[0]))
    return hits
def masks(plan,short):
    fmask=[0]*32;cmask={}
    for j,(f,c) in enumerate(plan):
        fmask[f]|=1<<j;cmask[c]=cmask.get(c,0)|(1<<j)
    return fmask,cmask,sum(1<<f for f in short)
def flags_mask(o,p,plan,mm):
    fm,cm,bad=mm;prior=sum(1<<f for f in o);mask=sum(1<<j for j in p)
    loc=0
    for j in p:loc|=1<<plan[j][0]
    owners=loc|prior;hits=[]
    assert owners.bit_count()>=2
    if not prior:
        if not loc & ~bad:hits.append(('past',0))
        if mask.bit_count()==2:hits.append(('two',*p))
        c=plan[p[0]][1]
        if not mask & ~cm[c]:hits.append(('action',c))
        if loc.bit_count()==2:hits.append(('origins',(loc&-loc).bit_length()-1,loc.bit_length()-1))
    if owners.bit_count()==2:
        hits.append(('twofull',(owners&-owners).bit_length()-1,owners.bit_length()-1))
        for f in {owners.bit_length()-1,(owners&-owners).bit_length()-1}:
            extra=mask & ~fm[f]
            if prior & ~(1<<f)==0 and extra.bit_count()==1:hits.append(('cross',f,extra.bit_length()-1))
    return hits
def group_result(keys,losses,ends,minimum):
    result={}
    for mode,n in TRIALS.items():
        impact=collections.defaultdict(list);terminal=collections.defaultdict(list)
        for k in keys:
            for e in losses[k]:
                if e[0]==mode:impact[e[1:]].append(k)
            for e in ends[k]:
                if e[0]==mode:terminal[e[1:]].append(k)
        assert len(impact)<=n
        worst=min(impact,key=lambda e:(-len(impact[e]),e)) if impact else None
        lost=impact[worst] if worst is not None else []
        result[mode]=dict(scenarios=n,failed=len(impact),end_failed=len(terminal),only_internal=len(impact.keys()-terminal.keys()),
            affected=len(set(itertools.chain.from_iterable(impact.values()))),
            worst=list(worst) if worst is not None else None,worst_retained=len(keys)-len(lost),worst_lost=lost,
            worst_endpoint_loss=len(terminal.get(worst,[])))
    result['n']=len(keys)
    result['cuts']=dict(sorted(collections.Counter(str(minimum[k]) for k in keys).items()))
    result['two_guarantee']=not result['two']['failed']
    return result
def stress(out,cold):
    seal=load(out/'SEAL.json');verify(seal['files'])
    assert not seal['labels_read'] and seal['wall_ns']<load(out/'INDEPENDENT_START.json')['wall_ns']
    raw=load(out/('COLD_ATLAS.json' if cold else 'MAIN_ATLAS.json'))
    z=load(A/('INDEPENDENT.json' if cold else 'MAIN.json'))['design']
    atlas=unpack(raw['intervals'])
    plan=atlas['meta']['plan'];fs=atlas['meta']['families']
    prior=history(out,cold,z)
    short={i for i,n in enumerate(fs) if not prior[n+'-V0-B0'][3]}
    groups,context=cohort(cold,sorted(atlas['lines']))
    mm=None if cold else masks(plan,short)
    def events(o,p):
        return flags_set(o,p,plan,short) if cold else flags_mask(o,p,plan,mm)
    losses={};ends={};minimum={};details={};incidence={}
    for k,(points,atoms) in atlas['lines'].items():
        no_w=[s for s in atoms if not s[2]]
        proof=min(no_w,key=lambda v:(len(v[3]),v[3],v[0]))
        minimum[k]=len(proof[3])
        losses[k]={e for a,b,o,p in atoms for e in events(o,p)}
        ends[k]={e for item in points if item is not None for e in events(*item)}
        assert ends[k]<=losses[k]
        assert (minimum[k]==2)==any(e[0]=='two' for e in losses[k])
        incidence[k]=[sorted(losses[k]),sorted(ends[k])]
        if k in groups['focus']:
            details[k]=dict(minimum=minimum[k],witness=proof,origin_pair_count=sum(e[0]=='origins' for e in losses[k]),
                fails_b0=('past',0) in losses[k],pairs=[list(e[1:]) for e in sorted(losses[k]) if e[0]=='two'],
                endpoint_pairs=[list(e[1:]) for e in sorted(ends[k]) if e[0]=='two'])
    resource(out)
    tab={g:group_result(keys,losses,ends,minimum) for g,keys in groups.items()}
    for name in ['all','protect','gain','focus']:
        for key in ('one','origin','onefull','mirror'):assert tab[name][key]['failed']==0
    for mode in ('two','origins','twofull','cross','action'):
        for g in groups:
            e=tab[g][mode]['worst']
            if e is None:continue
            hit=tab[g][mode]['worst_lost']
            assert all((mode,*e) in losses[k] for k in hit)
    # Distinct branch keys must stay distinct, even if they use the same command.
    worst=tab['all']['two']['worst']
    witness={}
    if worst is not None:
        for k in tab['all']['two']['worst_lost']:
            cells=[[a,b] for a,b,o,p in atlas['lines'][k][1] if not o and p==worst]
            assert cells
            witness[k]=dict(open=cells,ends_lost=('two',*worst) in ends[k])
    return dict(summary=tab,focus=details,groups={g:v for g,v in groups.items() if g!='all'},history=prior,
        short=sorted(short),stress_missing=sum(f in short for f,i in plan),assigned=collections.Counter(map(str,atlas['meta']['assigned_blocks'])),
        context=context,proof=witness,incidence=pack(incidence),seal=sha(out/'SEAL.json'))
