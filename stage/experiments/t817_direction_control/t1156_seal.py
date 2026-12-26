"""Seal the single synthetic run. No fit or trajectory readers."""
import datetime,re,shutil
from t1156_io import x,E,O,STATUS,D,P,PRIOR,BASE,os,time,hashlib,subprocess,rel,run,get,check,verify,retired,locks,services,write,load,np
from t1093_gpu import smi,UUID

REPORT=D/'T1156_SYNTHETIC_REPORT.md'
ENTRY="**T1156 仅合成数值独审通过。几何正首报路径未覆盖，Actor NO-GO。** [协议](day_20261206/global_static_fixed_panel/T1156_SYNTHETIC_PROTOCOL.md) · [报告与缺口](day_20261206/global_static_fixed_panel/T1156_SYNTHETIC_REPORT.md) · [登记](../runs/t817_direction_control/t1156_synthetic/REGISTRATION.json) · [逐窗](../runs/t817_direction_control/t1156_synthetic/NUMERIC.npz) · [主结果](../runs/t817_direction_control/t1156_synthetic/RESULT.json) · [独审](../runs/t817_direction_control/t1156_synthetic/INDEPENDENT.json) · [读回](../runs/t817_direction_control/t1156_synthetic/LOCAL_READBACK.json) · [收据](../runs/t817_direction_control/t1156_synthetic/RECEIPT.sha256)\n\n32 个虚构组、288 窗，H 18 列、A 24 列。两路各 64 次双输出求解，第 65 个新键均拒绝。独审逐项一致。1,728 个窗×方法×角色组合中 162 项缺测，1,566 项可估但接触与首破均未报。迟报只验过手工向量。T1151–55 继续作废，T1150 仍为最近有效事后重建。已见开发后碰 1/6，Q 884/972，44/837 超距，方向与安全门未清。零真实轨迹读取、物理、策略查询、风险头、Q 和真实 Actor 更新，闭环未测。远端未核。\n\n下一块先查本轮收据、独审与后续登记，建议仅做零求解、零真实行的解析相交几何及来源拒绝测试，确保前后两人都有可核的接触与首破正例。不得重开旧入口、改已封存样例、重发或重算。未登记下轮。\n\n"
def put(p,b):
    with p.open('xb') as f:f.write(b);f.flush();os.fsync(f.fileno())
    assert p.read_bytes()==b
def ledger(p,entries):
    put(p,''.join(h+'  '+k+'\n' for k,h in sorted(entries.items())).encode())
    subprocess.run(['sha256sum','--quiet','-c',str(p)],cwd=x.ROOT,check=True,timeout=45)
def seal(g,stack):
    locks(stack)
    roles='REGISTRATION INPUT_START INPUTS START RESULT AUDIT_START INDEPENDENT'.split()
    array_names='PACKETS LABELS FEATURES NUMERIC'.split()
    assert {p.name for p in O.iterdir()}=={k+'.json' for k in roles}|{k+'.npz' for k in array_names}
    files=[O/(k+'.json') for k in roles]+[O/(k+'.npz') for k in array_names]
    assert not any(p.is_symlink() for p in files)
    h={p.stem:x.sha(p) for p in files}
    assert h['REGISTRATION']=='a38aa7f1bf7e74bd86eab6787ce7cbdc3db10c75e2817326263ebb648e46afdc'
    assert h['INDEPENDENT']=='b6e45c5a98c6b39ed4694e738bc6d51b01e40039fad55ae2a844578c704185ea'
    rows=[get(k) for k in roles]
    reg,inp_start,inp,start,r,a_start,a=rows
    exits={name:retired(v) for name,v in zip(roles,rows)}
    assert len(set(map(tuple,exits.values())))==4
    assert all(v['cpu']==[14] and all(v[k]==val for k,val in BASE.items()) for v in rows)
    assert all(t['wall_ns']<u['wall_ns'] for t,u in zip(rows,rows[1:]))
    assert reg['prior_status']==PRIOR and reg['features']==[18,24] and reg['split']=='SYNTHETIC_ONLY'
    assert len(reg['retired_predecessors'])==182 and len(reg['pins'])==27
    assert reg['seconds']==180 and reg['bytes']==32*2**20
    for name,end in [('INPUT_START','INPUTS'),('START','RESULT'),('AUDIT_START','INDEPENDENT')]:
        z=get(end)
        assert z['start']==h[name] and exits[name]==exits[end]
        assert (z['wall_ns']-get(name)['wall_ns'])/1e9<180 and z['resources']['elapsed_s']<180
    assert all(v['reg']==h['REGISTRATION'] for v in rows[1:])
    assert start['inputs']==h['INPUTS'] and a_start['primary_retired']==exits['RESULT']
    for k in array_names[:2]:assert inp[k.lower()]==h[k]
    for v in (a_start,a,r):
        for k in array_names[2:]:assert v[k.lower()]==h[k]
    assert a_start['result']==a['result']==h['RESULT']
    assert r['status']=='SYNTHETIC_PRIMARY_ONLY' and a['status']=='PASS_SYNTHETIC_ONLY'
    assert r['summary']==a['summary']==dict(labels=[37,87,87,77],valid=51426,missing=[27,27],nodes=[211,124,37],
        end_without_motion=19,pairs=1152,local=320,empty=dict(n=0,status='NOT_ESTIMABLE',value=None))
    assert r['gpu_uuid']==UUID and r['gpu_checks']==11 and r['peak_bytes']==15929344
    for v in (a,r):assert v['solves']==v['cache_hits']==reg['limit_per_route']==64 and v['overflow_rejected'] and v['oracle_error']<1e-8
    assert sum(a['values_compared'].values())==817696 and len(a['values_compared'])==16
    assert max(a['max_abs'].values())<1e-7
    check(g)
    # Readback checks count stored flags, never regenerate predictions.
    z=load('NUMERIC');e=z['events']
    assert e.shape==(288,3,2,4) and z['motion'].shape==(288,3,301,2)
    coverage={}
    for col,key in enumerate(['contact','below50']):
        w=e[:,:,:,col]
        counts=[int((w<0).sum()),int((w==0).sum()),int((w>0).sum())]
        assert counts==[162,1566,0]
        coverage[key]=dict(missing=counts[0],untriggered=counts[1],triggered=counts[2])
    assert np.unique(z['timing'],return_counts=True)[0].tolist()==[-3,-2,-1]
    assert np.unique(z['timing'],return_counts=True)[1].tolist()==[1206,48,474]
    for j in [4,5]:
        assert int((z['pairs'][:,j]==-2).sum())==555 and int((z['pairs'][:,j]==-1).sum())==1
    assert not set(smi('compute-apps=pid').split()).intersection(str(v['pid']) for v in rows)
    old=STATUS.read_bytes();assert hashlib.sha256(old).hexdigest()==PRIOR
    stamp=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y-%m-%d %H:%M ')
    head=(stamp+ENTRY).encode();version=head+old
    put(O/'STATUS_ENTRY.md',head)
    sources=[*E.glob('t1156_*.py'),*D.glob('T1156_*.md')]
    assert len(sources)==7 and P in sources and REPORT in sources
    pins=dict(reg['pins'])
    for p in [*sources,*files,O/'STATUS_ENTRY.md']:
        assert not p.is_symlink() and pins.setdefault(rel(p),x.sha(p))==x.sha(p)
    verify(g,pins)
    links=set()
    for base,s in [(D,REPORT.read_text()),(D,P.read_text()),(STATUS.parent,head.decode())]:
        for name in re.findall(r'\]\(([^)]+)\)',s):
            if name.startswith('https://'):continue
            p=(base/name).resolve()
            assert rel(p) in pins or p in [O/'LOCAL_READBACK.json',O/'RECEIPT.sha256'],name
            links.add(rel(p))
    ledger(O/'SHA256.txt',pins)
    used=sum(p.stat().st_size for p in [*sources,*O.iterdir()])+len(version)
    assert used+65536<reg['bytes'] and shutil.disk_usage(x.ROOT).free>40*2**30
    check(g);services()
    ack=dict(status='LOCAL_READBACK_PASS_SYNTHETIC_ONLY',audit=a['status'],scope='synthetic engineering only',
        decision='NO-GO',last_valid_science='T1150',invalid=['T1151','T1152','T1153','T1154','T1155'],
        full_positive_path='NOT_EXERCISED',coverage=coverage,real_replay_authorized=False,
        files=len(pins),links=sorted(links),retired_by_role=exits,retired_predecessors=reg['retired_predecessors'],
        status_before=PRIOR,status_after=hashlib.sha256(version).hexdigest(),sha256_list=x.sha(O/'SHA256.txt'),
        budget=reg['bytes'],bytes_with_status_before_receipt=used,registration=h['REGISTRATION'],report_sha=x.sha(REPORT),
        result=h['RESULT'],independent=h['INDEPENDENT'],gpu=dict(uuid=UUID,own_remaining=False),
        solves_per_route=64,resources=g.stats(),**BASE,**x.identity())
    write('LOCAL_READBACK',ack)
    ledger(O/'RECEIPT.sha256',{rel(p):x.sha(p) for p in [O/'LOCAL_READBACK.json',O/'SHA256.txt']})
    assert all((x.ROOT/k).is_file() for k in links)
    tmp=O/'STATUS.tmp';put(tmp,version)
    actual=sum(p.stat().st_size for p in [*sources,*O.iterdir()])
    assert actual<reg['bytes'] and x.sha(tmp)==ack['status_after'] and x.sha(STATUS)==PRIOR
    g.check(True);services()
    assert time.monotonic()-g.start<180 and not (O/'STOP').exists()
    os.replace(tmp,STATUS);assert STATUS.read_bytes()==version
    print('SYNTHETIC_SEALED',len(pins),len(links),actual,x.sha(O/'RECEIPT.sha256'),x.sha(STATUS))
if __name__=='__main__':run(seal)
