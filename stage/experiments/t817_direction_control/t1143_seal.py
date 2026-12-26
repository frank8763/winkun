"""Metadata-only T1143 close. Freeze all inputs and verify local hashes before status installation."""
import datetime,hashlib,os,re,sys,time,subprocess
from t1143_io import x,R,D,E,O,W,H,BASE,REG,STATUS,PRIOR,run,check,get,retired,verify,rel,services
REPORT=D/'T1143_TRIANGLE_REPORT.md';PLAN=O/'CLOSE_PLAN.json'
ENTRY="**T1143 同卡三角检验排除了把事后扣项 D 直接写成逐轨迹分数。主三角 64/64 差额不闭合，2 个严格环。五条全比较在 7 张卡上出现 13 个环，环内均无碰且跑满。Actor NO-GO。** [报告](day_20261206/global_static_fixed_panel/T1143_TRIANGLE_REPORT.md) · [协议](day_20261206/global_static_fixed_panel/T1143_TRIANGLE_PROTOCOL.md) · [登记和原始路径](../runs/t817_direction_control/t1143_triangle/REGISTRATION.json) · [逐卡](../runs/t817_direction_control/t1143_triangle/CASES.json) · [主结果](../runs/t817_direction_control/t1143_triangle/RESULT.json) · [独审](../runs/t817_direction_control/t1143_triangle/INDEPENDENT.json) · [校勘](day_20261206/global_static_fixed_panel/T1143_CLOSE_NOTE.md) · [读回](../runs/t817_direction_control/t1143_triangle/LOCAL_READBACK.json) · [收据](../runs/t817_direction_control/t1143_triangle/RECEIPT.sha256)\n\n已见 TRAIN 8 族 64 卡，N/L/R/LH/RH 共 320 条封存记录。原生 G 与自身恢复扣项 S 无环。五条全比较 D 在单侧碰撞 136/136 对偏好无碰，在等长无碰、全程达标状态不同的 83 对只排对 25 对，低于 G 的 49 对。原同向 15 对 D 全对，S 仅 9/15。D 不可用于标量奖励或 Q 目标，保留真实 G。报告初稿等长误写平局、错列反例和封存脚本编译拒绝已留存。独立 GPU/CPU 结果一致。零新增积分、策略查询、辅助拟合或 Actor 更新，闭环收益未测。后碰检出 1/6、Q 排序 884/972、44/837 原行为超距、同拍支持、方向冲突及工程门未过。远端未核。\n\n下一候选先查 T1136、T1139、T1140 与 T1097–T1111 的已有检查，限定已见 TRAIN，核同一决策历史、同拍支持和冻结续行下是否存在可辨碰撞或全程 50 mm 变化的单拍对照，要求介入前尚有余量。保留未观察段，不能把多拍差额写入单拍 Q。无合格对照就列具体缺口，另立最小验证设计。未登记下一项，禁止重启 T1143、盲目扩样、改奖励或训练 Actor。\n\n"
def files():
    return sorted(p for p in [*O.rglob('*'),*D.glob('T1143*'),*E.glob('t1143*')] if p.is_file())
def links():
    found=set()
    for folder,body in [(STATUS.parent,ENTRY)]+[(D,p.read_text()) for p in D.glob('T1143*.md')]:
        for k in re.findall(r'\]\(([^)]+)\)',body):
            if k.startswith('https://'):continue
            path=(folder/k).resolve()
            assert path.is_relative_to(x.ROOT) and (path.is_file() or path in [O/'RECEIPT.sha256',O/'LOCAL_READBACK.json',O/'SHA256.txt']),k
            found.add(rel(path))
    return sorted(found)
def validate(g):
    check(g);keys='REGISTRATION START RESULT AUDIT_START INDEPENDENT'.split()
    ids=sorted(set(tuple(retired(get(k))) for k in keys+['EDITORIAL']))
    h=lambda k:x.sha(O/(k+'.json'))
    assert h('REGISTRATION')=='c4188e61a469cd3f19b9b2c768c469059db28fb71b0d366016905e1af1958144'
    assert h('RESULT')=='b7dae8f20286568dc7d7468a3216c48df645f1547250c6a046e0fc3c354b9e0a'
    assert h('INDEPENDENT')=='76145c03c829a381fbdced1446734667937f3c9b0a92d05a7e0959de8607c5ba'
    for k in keys:assert all(get(k)[a]==b for a,b in BASE.items())
    verify(get('EDITORIAL')['pins'],g)
    r=get('RESULT');a=get('INDEPENDENT');s=get('AUDIT_START')
    assert r['reg']==get('START')['reg']==s['reg']==h('REGISTRATION') and h('RESULT')==s['result']
    assert a['start']==h('AUDIT_START') and r['cases']==h('CASES')==s['cases']
    assert a['status']=='PASS_INDEPENDENT_RECONSTRUCTION' and r['status']=='COMPLETE' and r['summary']==a['summary']
    for k,v in dict(lines=449151,shared=755811,edges=640,arms=320,triangles=640,old_pairs=128,tests=6).items():assert r[k]==a[k]==v
    assert max(a['clock_error'],r['clock_error'])<=1e-10 and max(a['old_error'],r['old_error'],a['case_error'])<=1e-8
    assert r['gpu_cards']==64 and r['peak_bytes']>0
    assert not any(v for group in a['summary']['gates'].values() for v in group.values())
    data=get('CASES');assert len(data)==64
    for scope,counts,maximum in [('NLR',[64,64,17,17,2,2],('T1109-F0006-W0-V0_O','N>L>R',14.480440)),
                                ('five',[640,635,213,212,13,7],('T1109-F0013-W1-V1_M','N>R>LH',18.318944))]:
        rows=[(n,k,z) for n,r0 in data.items() for k,z in r0['tri'].items() if scope=='five' or k=='N>L>R']
        loops=[(n,k,z) for n,k,z in rows if z['cycle_tie']['D'][0]]
        assert [len(rows),sum(z['nonadd'] for _,_,z in rows),sum(z['equal'] for _,_,z in rows),
            sum(z['equal'] and z['nonadd'] for _,_,z in rows),len(loops),len({n for n,k,z in loops})]==counts
        assert all(not z['cycle_tie'][m][1] for _,_,z in rows for m in 'GDS')
        assert all(all(data[n]['arms'][a0]['steps']==1800 and not data[n]['arms'][a0]['contact'] for a0 in k.split('>')) for n,k,z in loops)
        assert sum(data[n]['arms'][a0]['full'] for n,k,z in loops for a0 in k.split('>'))==1
        top=max(rows,key=lambda row:abs(row[2]['curl']['D']))
        assert top[:2]==maximum[:2] and abs(abs(top[2]['curl']['D'])-maximum[2])<5e-7
        if scope=='NLR':
            assert sorted(n for n,k,z in loops)==['T1109-F0012-W1-V1_M','T1109-F0013-W1-V1_O']
            for n,k,z in loops:assert [data[n]['edge'][e]['signs'][1] for e in ('N>L','L>R','N>R')]==[-1,-1,1]
    pairs=a['summary']['pairs']
    for key,expected in [('NLR/contact',[60,9,60,27]),('NLR/pass',[24,15,7,6]),('five/contact',[136,33,136,64]),
        ('five/pass',[83,49,25,18]),('BH/contact',[9,7,9,7]),('BH/pass',[6,2,6,2])]:
        assert [pairs[key][k] for k in ['n','G1','D1','S1']]==expected
    for z in ['F0012-W1-V1_M','F0013-W1-V1_O','212/213','423/427','14.480440','18.318944','Actor NO-GO','远端未核']:
        assert z in REPORT.read_text(),z
    pins=get('REGISTRATION')['pins']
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
    assert used+len(version)+65536<get('REGISTRATION')['limits']['bytes']==16*2**20
    gpu=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True,timeout=12).split()
    check(g);services()
    ack=dict(status='LOCAL_READBACK_PASS',decision='NO-GO',files=len(pins),links=len(l),audit=a['status'],gates=a['summary']['gates'],
        retired=ids,status_before=PRIOR,status_after=hashlib.sha256(version).hexdigest(),bytes_before_receipt=used,budget=16*2**20,
        sha256_list=x.sha(O/'SHA256.txt'),report_sha=x.sha(REPORT),lines_per_route=a['lines'],shared_per_route=a['shared'],
        triangles=640,episodes=320,cards=64,pairs=640,families=8,
        case_error=a['case_error'],old_error=a['old_error'],clock_error=a['clock_error'],nlr_cycles=2,five_cycles=13,
        gpu=dict(uuid=v['gpu_uuid'],cards=v['gpu_cards'],peak_bytes=v['peak_bytes'],own_remaining=str(v['pid']) in gpu),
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
