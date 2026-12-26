"""Metadata-only T1142 close. Freeze all inputs and verify local hashes before status installation."""
import datetime,hashlib,os,re,sys,time,subprocess
from t1142_io import x,R,D,E,O,W,H,BASE,REG,STATUS,PRIOR,run,check,get,retired,verify,rel,services
REPORT=D/'T1142_CORRIDOR_REPORT.md';PLAN=O/'CLOSE_PLAN.json'
ENTRY="**T1142 窄组自然后碰 15/15 张卡在实测姿态范围内有纵移无法保住双人 50 mm 的时刻，判据比四臂共同前方失守晚 64–272 ms。Actor NO-GO。** [报告](day_20261206/global_static_fixed_panel/T1142_CORRIDOR_REPORT.md) · [图](../runs/t817_direction_control/t1142_corridor/corridor.png) · [协议](day_20261206/global_static_fixed_panel/T1142_CORRIDOR_PROTOCOL.md) · [登记与原件路径](../runs/t817_direction_control/t1142_corridor/REGISTRATION.json) · [逐步下界](../runs/t817_direction_control/t1142_corridor/BOUNDS.npz) · [逐卡证据](../runs/t817_direction_control/t1142_corridor/CASES.json) · [结果](../runs/t817_direction_control/t1142_corridor/RESULT.json) · [独审](../runs/t817_direction_control/t1142_corridor/INDEPENDENT.json) · [读回](../runs/t817_direction_control/t1142_corridor/LOCAL_READBACK.json) · [收据](../runs/t817_direction_control/t1142_corridor/RECEIPT.sha256)\n\n仅 T1137 已见 TRAIN 8 族 64 卡。固定前后人分列、车心框、偏航包络和实测倾斜，允许沿新车头任意纵移。窄组自然后碰 15 卡的额外横移下界峰值为 106.52–279.55 mm，中位 223.41 mm。最早单臂失守第 659–796 步，8/15 不晚于 700 步。首次可证纵移不足第 878–975 步，晚于最早失守 330–478 ms，不能据此在线预警或断言布局无解。宽组自然后碰全长 13 张均未定。窄组自然后碰分支先对后人失守的 29 条中 25 条最近为后轮，共同前方失守时 60/60 条对前人最近为车身。第 700 步后增前减 128/128 对，到共同前方失守步仍同向 75/76，对照 F0013-W1-V0_M:R 反向，全称命题失败。逐步 GPU 与标量独审一致。零新增积分、查询、拟合、Actor 更新，闭环收益未测。后碰检出 1/6、Q 排序 884/972、44/837 原行为超距、同拍支持、回报冲突和全程门仍未过。远端未核。\n\n下一候选先查重和登记，优先对 T1141 事后差额做已见 TRAIN 同卡 N/L/R 三边可加性、严格偏好环与真实回报对照。固定共同起点，保留原终止长度、反例与对照，不能把双方未来作为训练信号。控制侧先核更早的前缀能否同时改善后轮与前部车身净空，核 T1126 提前反例、T1136 同拍支持，禁止继续延长同一驱动、选臂或扫参。后续任务未登记，禁止重启 T1142、读取开发或留出、扩布局或训练 Actor。\n\n"
def files():
    return sorted(p for p in [*O.rglob('*'),*D.glob('T1142*'),*E.glob('t1142*')] if p.is_file())
def links():
    found=set()
    for folder,body in [(STATUS.parent,ENTRY)]+[(D,p.read_text()) for p in D.glob('T1142*.md')]:
        for k in re.findall(r'\]\(([^)]+)\)',body):
            if k.startswith('https://'):continue
            path=(folder/k).resolve()
            assert path.is_relative_to(x.ROOT) and (path.is_file() or path in [O/'RECEIPT.sha256',O/'LOCAL_READBACK.json',O/'SHA256.txt']),k
            found.add(rel(path))
    return sorted(found)
def validate(g):
    check(g);keys='REGISTRATION START RESULT AUDIT_START INDEPENDENT FIGURE_PLAN FIGURE'.split()
    ids=sorted(set(tuple(retired(get(k))) for k in keys))
    h=lambda k:x.sha(O/(k+'.json'))
    assert h('REGISTRATION')=='0033e33111649d5e698c266027f7685155c30042ad82160e5e7d94d0fa6aec27'
    assert h('RESULT')=='6da0277b7a33355351caf8a4234e33e1538b2d23f766723558701c2c8444a5ee'
    assert h('INDEPENDENT')=='64a4b9b3acb6d3536c95049686ffb2a22e80a917dc0f9174ee045c4559ed517d'
    assert h('FIGURE')=='ce333aedd4d2743d69924cccffcabfbc7b8041da3c57dffef8a810577fa65add'
    for k in keys:assert all(get(k)[a]==b for a,b in BASE.items())
    r=get('RESULT');a=get('INDEPENDENT');f=get('FIGURE');s=get('AUDIT_START')
    assert r['reg']==get('START')['reg']==s['reg']==h('REGISTRATION') and h('RESULT')==s['result']
    assert a['start']==h('AUDIT_START') and f['plan']==h('FIGURE_PLAN')
    assert r['cases']==h('CASES') and r['bounds']==x.sha(O/'BOUNDS.npz')
    for k in ('png','svg'):assert f[k]==x.sha(O/('corridor.'+k))
    assert a['status']=='PASS_INDEPENDENT_RECONSTRUCTION' and r['status']=='COMPLETE' and r['summary']==a['summary']
    for k,v in dict(lines=347228,card_steps=48471,static=1147,distances=59644,tests=6).items():assert r[k]==a[k]==v
    assert max(a['clock_error'],r['clock_error'])<=1e-10 and max(a['static_error'],r['static_error'])==0.
    assert max(a['case_error'],a['bounds_error'])<=1e-8 and r['gpu_cards']==64 and r['peak_device_bytes']>0
    assert a['summary']['gates']==dict(narrow_all=True,wide_none=True,all700=True,both_every_F=False)
    groups=a['summary']['groups'];data=get('CASES');assert len(data)==64
    def numbers(k,fields):return [groups[k].get(i,0) for i in fields.split()]
    assert numbers('all','cards arms pairs trade700 F pairs_F both witness by_first by700 by_F by900')==[64,256,128,128,38,76,75,24,0,0,0,9]
    assert numbers('all','first_F_base first_F_front_wheel first_R_base first_R_rear_wheel no_first')==[99,52,12,67,26]
    assert numbers('narrow_rear','cards F witness by900 ticks first_F_base first_F_front_wheel first_R_base first_R_rear_wheel atF_F_base atF_R_base atF_R_rear_wheel')==[15,15,15,9,2281,26,5,4,25,60,54,6]
    for tag,expected in [('narrow_rear',[15,15,15,9,0,8]),('narrow_other',[17,17,9,0,0,8]),('wide_rear',[13,0,0,0,13,8]),('wide_other',[19,6,0,0,15,0])]:
        rows=[z for z in data.values() if z['width']+('_rear' if z['N']=='rear' else '_other')==tag]
        assert all(z['earliest'] is not None for z in rows)
        assert [len(rows),sum(bool(z['F']) for z in rows),sum(bool(z['first']) for z in rows),
            sum((z['first'] or 1900)<=900 for z in rows),sum(z['m']==1800 for z in rows),sum(z['earliest']<=700 for z in rows)]==expected
    assert f['exception']==['T1109-F0013-W1-V0_M:R'] and f['timing']['after_F_ms']==[64,156,272]
    assert [round(u,2) for u in f['timing']['peak_mm']]==[106.52,223.41,279.55]
    for z in ['64–272 ms','106.52–279.55 mm','75/76','25 条最近部件是后轮','未测','Actor NO-GO','远端未核']:
        assert z in REPORT.read_text(),z
    pins=get('REGISTRATION')['pins']
    for name,sha in get('FIGURE_PLAN')['pins'].items():assert pins.setdefault(name,sha)==sha
    for book,doc in [(W,'T1141_COMPONENT_NOTE.md'),(H,'T1136_HANDOFF_REPORT.md')]:
        old=book/'SHA256.txt';assert pins[rel(old)]==x.sha(old)
        k=rel(D/doc);pins[k]={row[66:]:row[:64] for row in old.read_text().splitlines()}[k]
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
    assert used+len(version)+65536<get('REGISTRATION')['limits']['bytes']==24*2**20
    gpu=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True,timeout=12).split()
    check(g);services()
    ack=dict(status='LOCAL_READBACK_PASS',decision='NO-GO',files=len(pins),links=len(l),audit=a['status'],gates=a['summary']['gates'],
        retired=ids,status_before=PRIOR,status_after=hashlib.sha256(version).hexdigest(),bytes_before_receipt=used,budget=24*2**20,
        sha256_list=x.sha(O/'SHA256.txt'),report_sha=x.sha(REPORT),lines_per_route=a['lines'],static_per_route=a['static'],
        card_steps=a['card_steps'],distances_per_route=a['distances'],episodes=256,cards=64,pairs=128,families=8,
        case_error=a['case_error'],bounds_error=a['bounds_error'],clock_error=a['clock_error'],static_error=a['static_error'],
        gpu=dict(uuid=v['gpu_uuid'],cards=v['gpu_cards'],peak_bytes=v['peak_device_bytes'],own_remaining=str(v['pid']) in gpu),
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
