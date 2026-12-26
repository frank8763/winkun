"""Strict offline reader for terminal cleanup races. The original ledger stays intact.
Derived from t990_confirm._ledger, t1071_reader.reconstruct and paper_t1068.assemble.data.
"""
import io,hashlib,json
import numpy as np
from t1071_reader import R,D,read,guard,s,ARMS,_episode
from t990_confirm import _read,_sha,_retired,CPUS,ROOT,_counts,_unpack
H=OUT=R/'t1073_cross'
AUTH=D/'T1073_FACTOR_AUTHORIZATION.json'
ALT=R/'t1073_readonly'
def loc(i,j):
    if j==0:role='center';n=i
    elif j<3:role='measure';n=2*i+j-1
    else:role='sequence';n=i
    block,offset=divmod(n,16)
    return H/role/f'slot{(offset-block)%16}'/str(block)

def ledger(work, stats):
    assert _read(work/'SAMPLING.json') == stats
    source = work/'ISOLATION.jsonl'
    assert _sha(source) == stats['ledger_sha256'] and stats['cpus'] == CPUS
    rows = list(map(json.loads, source.read_text().splitlines()))
    assert rows[0]['event'] == 'monitor' and rows[-1]['event'] == 'complete'
    assert [r['ns'] for r in rows] == sorted(r['ns'] for r in rows)
    children, exits, stopped, pauses, overlap = {}, set(), {}, [], []
    terminal = []
    manager = 14
    busy = set()
    for r in rows:
        kind = r['event']
        if kind == 'monitor':
            v = _read(work/'START.json')
            assert all(r[k] == v[k] for k in ('pid', 'ticks', 'cpu'))
        elif kind == 'monitor_move':
            assert manager == r['previous']
            manager = r['cpu']
            assert manager in CPUS and manager % 16 not in busy
        elif kind == 'overlap':
            busy = set(r['affected_cores'])
            assert busy and busy <= set(range(8, 16))
            assert {j % 16 for owner in r['owners'] for j in owner['cpus']} == busy
            overlap.append(dict(cores=sorted(busy), ns=r['ns'],
                                groups=sorted({x['group'] for x in r['owners']})))
        elif kind == 'clear':
            busy.clear()
        elif kind in ('spawn', 'exit', 'stop_sent', 'stop_observed', 'continue_sent', 'exit_during_stop'):
            slot = r['slot']
            ident = (r['pid'], r['ticks'], r['cpu'])
            assert CPUS[slot] == r['cpu'] and r['core'] == r['cpu'] % 16
            if kind == 'spawn':
                v = _read(work/f'slot{slot}'/'START.json')
                assert ident == (v['pid'], v['ticks'], v['cpu']) and slot not in children
                children[slot] = ident
                continue
            assert children[slot] == ident and slot not in exits
            if kind == 'exit':
                assert r['code'] == 0 and slot not in stopped
                exits.add(slot)
            elif kind == 'stop_sent':
                assert slot not in stopped
                stopped[slot] = [r['stop_ns']]
            elif kind == 'exit_during_stop':
                assert work.name=='center' and slot in (11,14)
                assert stopped.pop(slot)==[r['stop_ns']]
                request,=[x for x in rows if x['event']=='stop_sent' and x['slot']==slot and x['stop_ns']==r['stop_ns']]
                directory=work/f'slot{slot}'
                assert _read(directory/'END.json')['state']=='PASS'
                end=(directory/'END.json').stat().st_mtime_ns
                assert (directory/'RESULT.json').stat().st_mtime_ns<=end<request['wall_ns']<r['wall_ns']
                assert _retired(r['pid'],r['ticks'])
                terminal.append(dict(slot=slot,cpu=r['cpu'],pid=r['pid'],ticks=r['ticks'],
                    completion_before_request_ms=(request['wall_ns']-end)/1e6))
            elif kind == 'stop_observed':
                assert stopped[slot] == [r['stop_ns']]
                stopped[slot].append(r['ns'])
            else:
                start, observed = stopped.pop(slot)
                assert start == r['stop_ns'] <= observed <= r['continue_ns']
                assert r['core'] not in busy and r['elapsed_ns'] == r['continue_ns'] - start
                pauses.append(dict(cpu=r['cpu'], seconds=r['elapsed_ns']/1e9))
        else:
            assert kind in ('batch', 'complete'), kind
    assert not busy and not stopped and manager == 14
    assert set(children) == exits == set(range(16))
    assert len(pauses)==stats['resumes'] and len(pauses)+len(terminal)==stats['pauses']
    assert sorted(r['slot'] for r in terminal)==([11,14] if work.name=='center' else [])
    assert rows[-1]['samples'] == stats['samples'] and rows[-1]['overlap_samples'] == stats['overlap_samples']
    return dict(exit_during_stop=terminal,requests=stats['pauses'],workers=len(exits), samples=stats['samples'], overlap_samples=stats['overlap_samples'],
                waves=stats['waves'], pauses=pauses, overlap=overlap, ledger_sha256=_sha(source))



def reconstruct(d,pred,audit):
    proof=s.end('verify')
    assert audit['state']=='OFFLINE_PHYSICAL_VERIFIED' and not audit['missing'] and proof==s.end('zero')
    raw={(v['key'],v['arm']):v for v in s.end('score')['rows']}
    assert len(raw)==len(list(OUT.rglob('steps.u8')))==256
    cards=d['cards'];rows=[]
    for i in range(64):
        guard();key=f'L{i:02d}';c=cards[key];ref=None;arms=[]
        m=cards[f'L{i^1:02d}'];q=cards[f'L{i^2:02d}']
        assert (c['index'],c['family'],c['variant'],c['front_side'])==(i,i//8,(i//2)%2,(-1)**i)
        twin=cards[f'L{i^32:02d}']
        assert c['geometry']==i//8%4 and c['front_level']==i//32
        assert all(c[k]==twin[k] for k in c if k not in ('index','family','front_level','paths'))
        assert c['paths'][1:]==twin['paths'][1:] and c['paths'][0][0]==twin['paths'][0][0]
        assert (abs(c['paths'][0][1][2])<abs(twin['paths'][0][1][2]))==(i<32)
        peer=cards[f'L{i^4:02d}']
        assert c['controller']==(i//4)%2 and peer['controller']!=c['controller']
        assert all(c[k]==peer[k] for k in c if k not in ('index','controller','policy_sha'))
        assert c['policy_sha']!=peer['policy_sha'] and c['stratum']==(i//8)%4
        assert c['radii']==m['radii'] and c['policy_sha']==m['policy_sha']
        for k in ('pose','org','goal'):
            np.testing.assert_array_equal(np.asarray(c[k])*([1,-1,1] if k=='pose' else [1,-1]),m[k])
        for x,y in zip(c['paths'],m['paths'],strict=True):np.testing.assert_array_equal(np.array(x)*[1,1,-1],y)
        assert all(c[k]==q[k] for k in c if k not in ('index','variant','paths'))
        assert c['paths'][::2]==q['paths'][::2] and c['paths'][1][0]==q['paths'][1][0]
        assert c['paths'][1][0][0]==1 and c['paths'][1][1][:2]==q['paths'][1][1][:2]
        assert (abs(c['paths'][1][1][2])<abs(q['paths'][1][1][2]))==(c['variant']==0)
        for j,k in enumerate(ARMS):
            guard();r=raw[key,k];assert ROOT/r['source']==loc(i,j)
            a,ref=_episode(H,r,c,proof[key],ref);arms.append(a)
        assert arms[2]['pre']==arms[3]['pre'] and arms[2]['obs19']==arms[3]['obs19']==pred[i]['obs19']
        rows.append(dict(i=i,controller=c['controller'],family=c['family'],side=c['front_side'],variant=c['variant'],arms=arms))
    for i,r in enumerate(rows):
        for a,b in zip(r['arms'],rows[i^32]['arms'],strict=True):assert a['prefix05']==b['prefix05']
        for a,b in zip(r['arms'],rows[i^2]['arms'],strict=True):assert a['prefix10']==b['prefix10']
    assert _counts([a for r in rows for a in r['arms']])==audit['totals']
    assert {k:_counts([r['arms'][j] for r in rows]) for j,k in enumerate(ARMS)}==audit['analysis']['by_arm']
    return rows

def data(root):
    f=read(root/'FORECAST.json')['rows'];raw=read(ALT/'read/RESULT.json')
    assert root==OUT
    score={(z['key'],z['arm']):z for z in read(root/'score/RESULT.json')['rows']}
    records=[]
    for i,(p,r) in enumerate(zip(f,raw,strict=True)):
        guard();assert i==p['i']==r['i']
        arms=[];target=[]
        for h,z in enumerate(r['arms']):
            sr=score[f'L{i:02d}',z['arm']]
            assert sr['gap']==z['gap']+[z['third']] and sr['outcome']==z['outcome']
            arms.append(dict(gaps=sr['gap'],arrive=sr['goal'],end=sr['outcome'],contact=sr['contact'],steps=sr['steps'],future=z['future'],history=z['pre']))
        for h in [3,2]:
            folder=ROOT/score[f'L{i:02d}',r['arms'][h]['arm']]['source']
            assert folder.is_relative_to(root)
            done=read(folder/'DONE.json')
            assert _sha(folder/'trace.npz')==done['hashes']['trace.npz']
            with np.load(folder/'trace.npz',allow_pickle=False) as z:
                x=z['states'][:19];pose=z['poses'][:31]
            assert hashlib.sha256(x.tobytes()).hexdigest()==p['obs19']
            b=np.frombuffer(_unpack(folder,done,'physics.f64',136),'<f8').reshape(-1,17)
            tr=b[1799:3000:100,:3];assert tr.shape==(13,3) and np.array_equal(tr,pose[18:31])
            diff=tr[1:]-tr[0];angle=tr[0,2];c=math.cos(angle);sn=math.sin(angle)
            pt=diff@np.array([[c,-sn,0],[sn,c,0],[0,0,1.]])
            w=(pose[19:,0]-pose[18,0]+1j*(pose[19:,1]-pose[18,1]))*np.exp(-1j*pose[18,2])
            np.testing.assert_allclose(pt,np.c_[w.real,w.imag,pose[19:,2]-pose[18,2]],atol=1e-14,rtol=0)
            target.append(pt.tolist())
        pred=dict(old=p['reference'],main=p['original'],motion=p,straight=p['straight'])
        record=dict(i=i,arms=arms,target=target,theta=float(pose[18,2]-pose[0,2]),prefix=np.c_[x[:,:56],x[:,117:119]].tolist(),
               old_yaw=p['features'][0][10]*p['features'][0][2],sealed={k:z['joint'] for k,z in pred.items()},decisions={k:z['calibrated'] for k,z in pred.items()})
        records.append(record)
    return records

