"""Metadata-only T1145 close. Freeze all inputs and verify local hashes before status installation."""
import datetime,hashlib,os,re,sys,time,subprocess
from t1145_io import x,R,D,E,O,BASE,REG,STATUS,PRIOR,run,check,get,retired,verify,rel,services
REPORT=D/'T1145_HAZARD_REPORT.md';PLAN=O/'CLOSE_PLAN.json'
ENTRY="**T1145 分段竞争风险损失和独审通过，避碰区分失败。k=5 全部 2592 对中，整窗及三段类别均区分 0 对，保留碰撞步号区分 668 对，但真正一碰一无碰仍为 0/28。Actor NO-GO。** [报告](day_20261206/global_static_fixed_panel/T1145_HAZARD_REPORT.md) · [协议](day_20261206/global_static_fixed_panel/T1145_HAZARD_PROTOCOL.md) · [代码](../experiments/t817_direction_control/t1145_loss.py) · [登记及原件路径](../runs/t817_direction_control/t1145_hazard/REGISTRATION.json) · [逐窗与逐对](../runs/t817_direction_control/t1145_hazard/CASES.json) · [主结果](../runs/t817_direction_control/t1145_hazard/RESULT.json) · [独审](../runs/t817_direction_control/t1145_hazard/INDEPENDENT.json) · [读回](../runs/t817_direction_control/t1145_hazard/LOCAL_READBACK.json) · [收据](../runs/t817_direction_control/t1145_hazard/RECEIPT.sha256)\n\n只用 T1097 已见 TRAIN 32 族 72 起点。新增可区分的 419 对后碰中 348 对只差 2 ms。28 对终局分化仅在 F0001-V1、F0062-V1，接触发生在第 899 或 900 步，全部晚于原窗终点 800。达标分化为空，原后碰 200 条替代无一转双人达标。2214 个窗展开为 4698 段，完整回归与主 Brier 仍限 709 窗。T1110 的 32 张 B0 单列，隔离 128 条未来强制动作。固定数值梯度检验，零仿真、策略查询、拟合及 Actor 更新，闭环收益未测。完整后碰 1/6、Q 排序 884/972、44/837 超距、同拍支持、回报方向与工程门未过。远端未核。\n\n下一候选先查 T1098、T1117、T1140 与相关记录，另行预注册 k=5 原 300 步窗连续净空的排序能力及误差边界。以已见 TRAIN 28 对终局分化为主，分开前人、后人和双人较小值，保留同结局对照与空组。标签只作离线目标，不能送入策略、替换原门或延窗补阳性。未登记下一项，禁止重启 T1145 或训练 Actor。\n\n"
def files():
    return sorted(p for p in [*O.rglob('*'),*D.glob('T1145*'),*E.glob('t1145*')] if p.is_file())
def links():
    found=set()
    for folder,body in [(STATUS.parent,ENTRY)]+[(D,p.read_text()) for p in D.glob('T1145*.md')]:
        for k in re.findall(r'\]\(([^)]+)\)',body):
            if k.startswith('https://'):continue
            path=(folder/k).resolve()
            assert path.is_relative_to(x.ROOT) and (path.is_file() or path in [O/'RECEIPT.sha256',O/'LOCAL_READBACK.json',O/'SHA256.txt']),k
            found.add(rel(path))
    return sorted(found)
def validate(g):
    from collections import Counter
    check(g);keys='REGISTRATION START RESULT AUDIT_START INDEPENDENT'.split()
    ids=sorted(set(tuple(retired(get(k))) for k in keys))
    h=lambda k:x.sha(O/(k+'.json'))
    assert h('REGISTRATION')=='feefb09205807429fcaf88c031c2f332312e045fca5f8995234144edac31c6af'
    assert h('RESULT')=='2c4a447cebcb238ae3c203fcfa37101c9758dccacb75fdc2f8731a8d996b90f9'
    assert h('INDEPENDENT')=='b02d2f7201e47c738b47202503986e2e5776274449a4a4424eb7bfd22a8ea303'
    for k in keys:assert all(get(k)[a]==b for a,b in BASE.items())
    r=get('RESULT');a=get('INDEPENDENT');s=get('AUDIT_START')
    assert r['reg']==get('START')['reg']==s['reg']==h('REGISTRATION') and h('RESULT')==s['result']
    assert r['start']==h('START') and a['start']==h('AUDIT_START') and r['cases']==h('CASES')==s['cases']
    assert a['status']=='PASS_INDEPENDENT_RECONSTRUCTION' and r['status']=='COMPLETE' and r['summary']==a['summary']
    assert r['frames']==a['frames']==7672 and a['steps']==571386 and r['peak_bytes']>0
    assert max(a['clock_error'],r['clock_error'])<=1.75e-13 and a['case_error']<=1.5e-13
    assert max(a['mass_diff'],a['mass_error'],r['mass_error'])<=2.45e-15
    m=a['summary'];assert m['gates']==dict(contact=False,clear=False,rescue=False,software=True)
    assert m['counts']==dict(censored=692,front=216,front_full=0,full=709,observed_before_censor=1038,rear=600,rear_full=3,segments=4698)
    assert m['contacts']==302 and m['multiplicity']=={'2':90,'3':212}
    assert m['phases']==[dict(S=1912,F=72,R=230),dict(S=1264,F=72,R=230),dict(S=706,F=72,R=140)]
    assert len(m['fast'])==12 and m['fast'][0]==11 and m['fast'][-1]==92 and m['slow']==[894,899]
    for label,target in [('all',[2592,668,31,249,419,28,2,200]),('local',[720,148,26,60,88,4,1,100])]:
        z=m['profiles'][label]
        assert [z[k] for k in 'pairs step step_starts front_extra rear_extra contact contact_starts rear_B0'.split()]==target
        assert z['whole']==z['bin']==z['clear']==z['contact_step']==z['rescued']==0
    data=get('CASES');w=data['windows'];ep=data['episodes'];pairs=data['pairs']
    assert len(w)==2306 and len(ep)==680 and len(pairs)==2592 and len(data['quarantined'])==128
    assert Counter(v[0] for k,v in ep.items() if k.startswith('T1097'))==dict(timeout=346,front=72,rear=230)
    assert Counter(v[6] for v in pairs.values() if v[5]=='rear')=={1:348,2:62,3:8,4:1}
    times=[v[6] for v in pairs.values() if v[5]=='front'];assert min(times)==1 and max(times)==16
    assert Counter(k[:-3] for k,v in pairs.items() if v[3])=={'T1097-F0001-V1':20,'T1097-F0062-V1':8}
    for k,v in pairs.items():
        if not v[3]:continue
        ids=[k[:-3]+'-B'+j for j in k[-2:]]
        assert not any(v[:3]) and all(w[u+':5']['y']==0 and not ep[u][1] for u in ids)
        assert any(ep[u][0]=='rear' and ep[u][2] in [899,900] for u in ids)
    for b,n in [('0',679),('7',680)]:
        k='T1097-F0006-V1-B'+b
        assert ep[k]==['rear',False,n] and w[k+':5']['first'][1]==101
    assert ep['T1097-F0062-V1-B0']==['timeout',False,900] and ep['T1097-F0062-V1-B1']==['rear',False,900]
    assert all(w['T1097-F0062-V1-B'+b+':5']['first']==[0,0] for b in '01')
    assert Counter(len(v['parts']) for k,v in w.items() if k.startswith('T1097') and v['y'] is None)=={1:346,2:346}
    assert all(t in REPORT.read_text() for t in ['0/28','668','348/419','709','1/6','884/972','44/837','Actor NO-GO','远端未核'])
    pins=get('REGISTRATION')['pins'];assert len(pins)==2223 and len(get('REGISTRATION')['retired_predecessors'])==138
    verify(pins,g)
    return pins,[list(z) for z in ids],links()
def plan(g,stack):
    assert not PLAN.exists()
    pins,ids,l=validate(g)
    for p in files():
        assert not p.is_symlink() and pins.setdefault(rel(p),x.sha(p))==x.sha(p)
    verify(pins,g);check(g)
    assert not set(l)-set(pins)-{rel(O/k) for k in ['RECEIPT.sha256','LOCAL_READBACK.json','SHA256.txt']}
    x.write(PLAN,dict(pins=pins,retired=ids,links=l,seconds=120,prior_status=PRIOR,**BASE,**x.identity()))
    print('planned',len(pins),len(l),x.sha(PLAN))
def ledger(p,hashes):
    with p.open('x') as h:
        for name,digest in sorted(hashes.items()):h.write(digest+'  '+name+'\n')
        h.flush();os.fsync(h.fileno())
    subprocess.run(['sha256sum','--quiet','-c',str(p)],cwd=x.ROOT,timeout=45,check=True)
def seal(g,stack):
    q=x.read(PLAN);prior,ids,l=validate(g);assert ids==q['retired'] and l==q['links']
    ids.append(retired(q));pins=q['pins'];assert all(pins[k]==v for k,v in prior.items())
    verify(pins,g);assert set(map(rel,files()))-set(pins)=={rel(PLAN)}
    old=STATUS.read_bytes();assert hashlib.sha256(old).hexdigest()==q['prior_status']==PRIOR
    head=datetime.datetime.now().strftime('%Y-%m-%d %H:%M ')+ENTRY;version=head.encode()+old
    with (O/'STATUS_ENTRY.md').open('x') as h:h.write(head)
    for p in [PLAN,O/'STATUS_ENTRY.md']:pins[rel(p)]=x.sha(p)
    check(g);ledger(O/'SHA256.txt',pins)
    a=get('INDEPENDENT');v=get('RESULT')
    used=sum(p.stat().st_size for p in files())+len(head.encode())
    assert used+len(version)+65536<get('REGISTRATION')['limits']['bytes']==32*2**20
    gpu=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True,timeout=12).split()
    check(g);services()
    ack=dict(status='LOCAL_READBACK_PASS',decision='NO-GO',files=len(pins),links=len(l),audit=a['status'],gates=a['summary']['gates'],
        retired=ids,status_before=PRIOR,status_after=hashlib.sha256(version).hexdigest(),bytes_before_receipt=used,budget=32*2**20,
        sha256_list=x.sha(O/'SHA256.txt'),report_sha=x.sha(REPORT),audit_physical_rows=a['steps'],frames_per_route=a['frames'],
        train_episodes=648,controls=32,quarantined=128,train_families=32,pairs=2592,train_windows=2214,train_segments=4698,
        case_error=a['case_error'],clock_error=a['clock_error'],mass_error=a['mass_error'],timing_pairs=668,contact_identified=0,contact_pairs=28,
        gpu=dict(uuid=v['gpu_uuid'],probes=2306,backward_on_inputs=2,peak_bytes=v['peak_bytes'],own_remaining=str(v['pid']) in gpu),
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
