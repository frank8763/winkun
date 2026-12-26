"""T1148 metadata-only closure, never a scientific relaunch."""
import datetime,hashlib,os,re,sys,subprocess,time,fcntl
from t1148_io import x,R,D,E,O,BASE,REG,STATUS,PRIOR,run,check,get,retired,verify,rel,services
REPORT=D/'T1148_RANK_REPORT.md';NOTE=D/'T1148_PRIOR_CORRECTION.md';PLAN=O/'CLOSE_PLAN.json'
ENTRY="**T1148 限定只改超距动作的 Q 分数，精确上限 893/972，低于 924。独审一致，Actor NO-GO。** [报告](day_20261206/global_static_fixed_panel/T1148_RANK_REPORT.md) · [协议](day_20261206/global_static_fixed_panel/T1148_RANK_PROTOCOL.md) · [登记及来源](../runs/t817_direction_control/t1148_rank/REGISTRATION.json) · [逐对](../runs/t817_direction_control/t1148_rank/CASES.json) · [主结果](../runs/t817_direction_control/t1148_rank/RESULT.json) · [独审](../runs/t817_direction_control/t1148_rank/INDEPENDENT.json) · [本地读回](../runs/t817_direction_control/t1148_rank/LOCAL_READBACK.json) · [收据](../runs/t817_direction_control/t1148_rank/RECEIPT.sha256)\n\n已见 DEVELOPMENT 27 起点、243 行，原分数仍为 884/972。44/837 超距全在 k=5。44 行即使按真值任意改分，最多净救 9 对，另需至少改变 7 个有支持行的分数。放开全部 74 个缺同拍线段覆盖的动作，上限仍仅 912/972。局部 270 对全部满足该覆盖，仍错 23 对，含异终局 3/6。数学界限，不生成模型或动作。完整窗后碰 1/6、风险覆盖和后人误差、Q 排序、全行为与同拍支持、回报方向和双人全程 50 mm 等门未全部通过。零仿真、查询、辅助拟合、优化器和真实 Actor 更新，闭环收益未测。远端未核。\n\n**[勘误和故障记录](day_20261206/global_static_fixed_panel/T1148_PRIOR_CORRECTION.md)优先于下方 T1146–47 旧条目。** 两轮仅保留为探索。T1147 两路各读 648 轨迹，决策后 206,869 步超预算，未逐项核差。28 对是两个起点的 56 次引用、18 条唯一轨迹，双人达标 0/18。T1146 前人反向对子错列，早期失败后曾重发。原件不动，不重跑。\n\n下一候选先查 T1098、T1134–35、T1140、T1145 及后续登记，预注册仅 TRAIN 的 300 步窗尾首次后碰时刻误差分解，分开六帧可见相对运动、车身响应、前碰竞争和删失，保留 50 mm 首破。不得改窗、补标签、按已见开发调参或启动 Actor。下一项未登记、未发出。\n\n"
EXPECTED={
 'REGISTRATION':'b2899587aecf8fe47c016ce8e12dc6c6ff5e432edd563b756c1659291f96dd8e',
 'START':'5d4f48999a22cf475df7269153d4d9e6ede4a2e54449980b28a99473a5d62b93',
 'MASKS':'130d1e15b41e541a46575f77574128c616f020bfa499312ceb7c32a91f42be9b',
 'CASES':'86bb484dabb930ef9d2647096c3e0c2dc25998e3aec559cef8335a0ab5d7d2d5',
 'RESULT':'a788e843d0668e31d46aa17df5ac83ea370b157488afd748f7fffd44149e7738',
 'AUDIT_START':'9f6039de4ff74224ea6bf2a5a4bc3eb0f5fca3b842dfbdc485c41e69cd9af3f2',
 'INDEPENDENT':'35f12817bd44e8a13c6e737e3f675ca9c5ed9da9e69055885155e606a2e7c1ea'}
FUTURE={rel(O/n) for n in ['RECEIPT.sha256','LOCAL_READBACK.json','SHA256.txt']}
def files():
    return sorted(p for p in [*O.rglob('*'),*D.glob('T1148*'),*E.glob('t1148*')] if p.is_file())
def links():
    found=set()
    for folder,body in [(STATUS.parent,ENTRY)]+[(D,p.read_text()) for p in D.glob('T1148*.md')]:
        for k in re.findall(r'\]\(([^)]+)\)',body):
            if k.startswith('https://'):continue
            path=(folder/k).resolve()
            assert path.is_relative_to(x.ROOT) and (path.is_file() or rel(path) in FUTURE),k
            found.add(rel(path))
    return sorted(found)
def validate(g):
    check(g)
    for name,h in EXPECTED.items():assert x.sha(O/(name+'.json'))==h
    docs={k:get(k) for k in ['REGISTRATION','START','RESULT','AUDIT_START','INDEPENDENT']}
    exits={k:retired(z) for k,z in docs.items()}
    for k,z in docs.items():
        assert z['cpu']==[14] and all(z[a]==v for a,v in BASE.items())
        assert all(type(n)==int and n>0 for n in exits[k])
        if k!='REGISTRATION':assert z['reg']==EXPECTED['REGISTRATION']
    assert exits['START']==exits['RESULT']==docs['AUDIT_START']['primary_retired']
    assert exits['AUDIT_START']==exits['INDEPENDENT']
    assert len(set(map(tuple,exits.values())))==3
    assert [d['wall_ns'] for d in docs.values()]==sorted(d['wall_ns'] for d in docs.values())
    reg=docs['REGISTRATION'];pins=reg['pins']
    assert len(pins)==65 and len(reg['retired_predecessors'])==154
    for pid,ticks in reg['retired_predecessors']:retired(dict(pid=pid,ticks=ticks))
    v=docs['RESULT'];a=docs['INDEPENDENT']
    assert v['start']==EXPECTED['START'] and a['start']==EXPECTED['AUDIT_START']
    for d in [docs['AUDIT_START'],a]:assert d['result']==EXPECTED['RESULT']
    for d in [v,docs['AUDIT_START'],a]:
        assert d['cases']==EXPECTED['CASES'] and d['masks']==EXPECTED['MASKS']
    assert a['status']=='PASS_INDEPENDENT_RECONSTRUCTION' and v['status']=='COMPLETE' and a['full_comparison']
    assert a['mask_digest']==x.digest(get('MASKS'))
    assert a['order_states']==41472 and a['subsets']==13824 and a['pairs']==972 and a['rows']==837
    assert v['fixtures']==a['fixtures']==6 and v['peak_bytes']==18182656
    assert a['dist_diff']==a['rtg_diff']==v['rtg_diff']==a['contract_diff']==v['contract_diff']==0
    assert a['radius']==v['radius']==reg['d_max'] and x.dumps(a['summary'])==x.dumps(v['summary'])
    m=a['summary']
    assert m['steps']=={'5':[243,44],'6':[243,0],'7':[216,0],'8':[135,0]} and m['k5_unique']==328
    for p,stats in zip('ABCN',[(199,898,893,7),(199,898,893,7),(169,919,912,3),(243,884,884,11)]):
        b=m['bounds'][p];assert tuple(b[t] for t in ['fixed','loose','exact','extra'])==stats
        c=m['curves'][p];n=b['extra']
        assert len(c)==b['fixed']+1 and c[n-1]>48>=c[n] and 972-c[0]==b['exact'] and c[-1]==0
    for p in 'ABC':
        j=m['cross']['local'][p]
        assert j['S2']==[264,20] and j['D2']==[6,3] and sum(t[0] for t in j.values())==270
    prev=m['legacy']
    assert [prev[t] for t in 'all_episodes record_lines post500 uses unique starts timeout qualified positive_return recorded_cap'.split()]==[648,530869,206869,56,18,2,13,0,28,22400]
    assert prev['nonpositive']['300']==prev['nonpositive']['200']!=prev['nonpositive']['100']
    assert all(k in REPORT.read_text() for k in ['884/972','893/972','912/972','247/270','44/837','1/6','Actor NO-GO','远端未核'])
    assert all(k in NOTE.read_text() for k in ['530,869','206,869','0/18','T1146','T1147'])
    verify(pins,g)
    return pins,exits,links()
def plan(g,stack):
    assert not PLAN.exists() and {p.stem for p in O.iterdir()}==set(EXPECTED)
    pins,exits,l=validate(g)
    for p in files():
        assert not p.is_symlink() and pins.setdefault(rel(p),x.sha(p))==x.sha(p)
    verify(pins,g);check(g)
    assert not set(l)-set(pins)-FUTURE
    x.write(PLAN,dict(pins=pins,retired_by_role=exits,links=l,seconds=120,prior_status=PRIOR,**BASE,**x.identity()))
    print('planned',len(pins),len(l),x.sha(PLAN))
def ledger(p,hashes):
    with p.open('x') as h:
        for name,digest in sorted(hashes.items()):h.write(digest+'  '+name+'\n')
        h.flush();os.fsync(h.fileno())
    subprocess.run(['sha256sum','--quiet','-c',str(p)],cwd=x.ROOT,timeout=45,check=True)
def seal(g,stack):
    q=x.read(PLAN);prior,exits,l=validate(g)
    assert exits==q['retired_by_role'] and l==q['links']
    exits['CLOSE_PLAN']=retired(q);pins=q['pins'];assert all(pins[k]==v for k,v in prior.items())
    verify(pins,g);assert set(map(rel,files()))-set(pins)=={rel(PLAN)}
    old=STATUS.read_bytes();assert hashlib.sha256(old).hexdigest()==q['prior_status']==PRIOR
    head=datetime.datetime.now().strftime('%Y-%m-%d %H:%M ')+ENTRY;version=head.encode()+old
    with (O/'STATUS_ENTRY.md').open('x') as h:h.write(head)
    for p in [PLAN,O/'STATUS_ENTRY.md']:pins[rel(p)]=x.sha(p)
    check(g);ledger(O/'SHA256.txt',pins)
    a=get('INDEPENDENT');v=get('RESULT')
    used=sum(p.stat().st_size for p in files())+len(head.encode())
    assert used+len(version)+65536<get('REGISTRATION')['limits']['bytes']==24*2**20
    gpu=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True,timeout=12).split()
    check(g);services()
    ack=dict(status='LOCAL_READBACK_PASS',decision='NO-GO',files=len(pins),links=len(l),audit=a['status'],
        retired_by_role=exits,retired=sorted([list(row) for row in set(map(tuple,exits.values()))]),
        status_before=PRIOR,status_after=hashlib.sha256(version).hexdigest(),bytes_before_receipt=used,budget=24*2**20,
        sha256_list=x.sha(O/'SHA256.txt'),report_sha=x.sha(REPORT),correction_sha=x.sha(NOTE),
        result=EXPECTED['RESULT'],independent=EXPECTED['INDEPENDENT'],rows=837,scored=243,pairs=972,
        original=884,required=924,bounds=a['summary']['bounds'],local_errors=23,local_pairs=270,
        dist_diff=a['dist_diff'],legacy_scope='exploratory_only',gpu=dict(uuid=v['gpu_uuid'],peak_bytes=v['peak_bytes'],own_remaining=str(v['pid']) in gpu),
        resources=g.stats(),**BASE,**x.identity())
    assert not ack['gpu']['own_remaining']
    x.write(O/'LOCAL_READBACK.json',ack);assert get('LOCAL_READBACK')==ack
    ledger(O/'RECEIPT.sha256',{rel(p):x.sha(p) for p in (O/'LOCAL_READBACK.json',O/'SHA256.txt')})
    assert all((x.ROOT/k).is_file() for k in l)
    tmp=O/'STATUS.tmp'
    with tmp.open('xb') as h:h.write(version);h.flush();os.fsync(h.fileno())
    assert x.sha(tmp)==ack['status_after'] and x.sha(STATUS)==PRIOR
    g.check(True);assert time.monotonic()-g.start<120 and not (O/'STOP').exists()
    os.replace(tmp,STATUS);assert STATUS.read_bytes()==version
    print('sealed',len(pins),len(l),used,x.sha(O/'RECEIPT.sha256'),x.sha(STATUS))
if __name__=='__main__':run(dict(plan=plan,seal=seal)[sys.argv[1]])
