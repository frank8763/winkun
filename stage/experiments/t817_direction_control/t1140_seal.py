"""Local-only seal for the completed T1140 block. No trajectory decoding or training."""
import datetime,os,subprocess,hashlib,re,sys,time,shutil,fcntl
from t1140_io import x,O,R,D,E,BASE,STATUS,get,verify,retired,rel
PLAN=O/'CLOSE_PLAN.json';REPORT=D/'T1140_REAR_REPORT.md'
ENTRY="**T1140 后碰 230/230 有及时正窗，完整窗仅 3 次。原动作后碰的 25 个起点，其余 200 个动作仍全部后碰。Actor NO-GO。** [报告](day_20261206/global_static_fixed_panel/T1140_REAR_REPORT.md) · [协议](day_20261206/global_static_fixed_panel/T1140_REAR_PROTOCOL.md) · [登记](../runs/t817_direction_control/t1140_rear/REGISTRATION.json) · [逐条](../runs/t817_direction_control/t1140_rear/CASES.json) · [主结果](../runs/t817_direction_control/t1140_rear/RESULT.json) · [独审](../runs/t817_direction_control/t1140_rear/INDEPENDENT.json) · [时间补充](day_20261206/global_static_fixed_panel/T1140_PREFIX_NOTE.md) · [安全步数](../runs/t817_direction_control/t1140_rear/PREFIX.json) · [步数独审](../runs/t817_direction_control/t1140_rear/PREFIX_INDEPENDENT.json) · [图](../runs/t817_direction_control/t1140_rear/rear.png) · [故障接续](day_20261206/global_static_fixed_panel/T1140_SEAL_NOTE.md) · [本地读回](../runs/t817_direction_control/t1140_rear/LOCAL_READBACK.json) · [收据](../runs/t817_direction_control/t1140_rear/RECEIPT.sha256)\n\nT1097 已见 TRAIN 32 族，72 起点每处 9 臂。后碰来自 27 个起点，全部能在双人首次低于 50 mm 前 200–406 ms 进入碰撞窗，完整阳性均恰在第 900 步接触。原 600 ms 内，接触标签、联合首破标签、首次失守前安全步数分别在 0、1、34 个起点随动作变化。至 900 步接触分化仅 2 个起点，双人全程达标分化为 0，30 个全达标，42 个全失守。707 对安全步数不同，419 对原生回报偏向更早失守。仍未通过风险、Q、动作支持及工程门。零新增物理、查询、拟合及 Actor 更新，闭环收益未测。远端未核。\n\n下一候选只用已见 TRAIN，先查同类结果和登记。核 T1137 六对同前缀达标变化的安全步数在原 600 ms 内是否比二值首破更能辨别方向。按全部 128 对核假变化、完整窗与删失，区分同拍动作支持和净空时域，不混 T1097 的 900 步截断和 T1137 的 1800 步判据。先核可识别性，若与 T1138/T1139 已有指标等价则跳过，转查双人最小净空达到时刻、前后交换及原生接近项归因。未登记后续，不重启 T1140、不动开发或留出、不训练。\n\n"
FAILS={'T1140_FAIL_1797609976118775063.json':'368fed50687705e2a35d56f15d53bddbb6bf013eacaf418d89ffa35bc5fa5cf7',
       'T1140_FAIL_1797610532163363047.json':'411bf48da06672eedbe17cacbc2cc71457012fd93e3210ac88b9e7416d844321'}
def check(g):
    g.check(True)
    assert time.monotonic()-g.start<120 and not (O/'STOP').exists() and not (O/'RECEIPT.sha256').exists()
    assert {p.name:x.sha(p) for p in O.glob('*FAIL*')}==FAILS and not list(D.glob('T1140_FAIL*'))
    assert x.sha(STATUS)==get('REGISTRATION')['prior_status']=='c8ad57d3814a763b21b4fa573b9b2ce24866912e65c7216cede0aaa7778a3ada'
    assert shutil.disk_usage(R).free>=40*2**30
    assert not subprocess.check_output(['systemctl','--user','list-units','stage*.service','--state=running,activating','--no-legend'],text=True).strip()
def files():
    return [p for p in [*O.rglob('*'),*D.glob('T1140*'),*E.glob('t1140*')] if p.is_file()]
def digest(key):return x.sha(O/(key+'.json'))
def certificates(g):
    check(g);ids=set()
    expected={'REGISTRATION':'53aa9d5b4037239226b2d9b64963a9e1e56f6e7e3e86b38d67fed21ee330cd09',
       'RESULT':'2cf985d0607f8ab68d344c3314b565a7ccc5ecd828207ee3d584c0ec36ac3b3a',
       'INDEPENDENT':'8bd6193aca1327fe0035665fa518d3d531b69133813c73d9636c62c4cb16a37e',
       'PREFIX':'8c895a568e689cb8fea8b28e132bd091cb5378cb5de3ad161bed08b314b56f12',
       'PREFIX_INDEPENDENT':'9a1c41585e08dda71e45e960d0b77847129157c4a623514796fc245d397bc1ef',
       'FIGURE':'4c0d6e37c593e7638e59bcb5f1e80021cdd1c4933084519e4be750ea7956e153'}
    for k,h in expected.items():assert digest(k)==h,k
    for k in 'REGISTRATION START RESULT AUDIT_START AUDIT_PLAN AUDIT_CONTINUED_START INDEPENDENT PREFIX_PLAN PREFIX_START PREFIX PREFIX_AUDIT_START PREFIX_INDEPENDENT FIGURE_PLAN FIGURE'.split()+[s[:-5] for s in FAILS]:
        v=get(k);assert all(v[key]==val for key,val in BASE.items()) and v['cpu']==[14]
        ids.add(tuple(retired(v)))
        if 'pins' in v:verify(v['pins'],g)
    for source,links in [('REGISTRATION','START.reg RESULT.reg AUDIT_START.reg AUDIT_CONTINUED_START.reg'),('START','RESULT.start'),
        ('CASES','RESULT.cases AUDIT_START.cases AUDIT_CONTINUED_START.cases'),('RESULT','AUDIT_START.result AUDIT_CONTINUED_START.result'),
        ('AUDIT_CONTINUED_START','INDEPENDENT.start'),('PREFIX_PLAN','PREFIX_START.plan PREFIX_AUDIT_START.plan'),
        ('PREFIX_START','PREFIX.start'),('PREFIX','PREFIX_AUDIT_START.source'),('PREFIX_AUDIT_START','PREFIX_INDEPENDENT.start'),('FIGURE_PLAN','FIGURE.plan')]:
        for item in links.split():
            k,n=item.split('.');assert get(k)[n]==digest(source),item
    for k in ('png','svg'):assert get('FIGURE')[k]==x.sha(O/('rear.'+k))
    a=get('INDEPENDENT');b=get('PREFIX_INDEPENDENT');v=get('RESULT');fig=get('FIGURE')
    assert a['status']=='PASS_INDEPENDENT_RECONSTRUCTION' and a['tests']==16 and v['tests']==15
    assert all(a[k]==v[k] for k in ['profiles','actions','prefix','speeds','gates','unique'])
    assert len(a['profiles'])==44 and a['unique']==2214 and a['max_difference']<=1e-8 and v['device']['device']=='cuda'
    assert b['status']=='PASS_DISCRETE_COUNTS' and not b['gate'] and b['indicators']==194400 and b['stats']==get('PREFIX')['stats']
    assert fig['contact']==[230,230,3] and fig['varied']==[0,1,34,2,0] and fig['small']==21
    def values(d,n):return [d.get(k,0) for k in n.split()]
    assert values(a['profiles']['all'],'n steps windows first_none end_rear rear_starts end_front end_timeout C_1 C_0 C_?')==[648,530869,2214,270,230,27,72,346,816,706,692]
    assert values(a['profiles']['rear'],'C_joint C_joint_full J_joint_full')==[230,3,14] and b['lead']==[100,203]
    assert values(a['prefix'],'B0_rear alternative_rear')==[25,200]
    assert values(b['stats']['all'],'pairs diff G-1 G1 same_end_diff U1 U0 J1 J0 binary_order1 binary_order0')==[2592,707,419,288,689,18,10,20,8,4,24]
    assert values(a['actions']['all'],'C900 C900_starts G1 safe900')==[28,2,28,0]
    assert values(a['speeds']['rear'],'rear rear_fixed joint joint_fixed signal_1')==[216,96,251,111,32]
    assert b['stats']['all_safe']['starts']==30 and b['stats']['all_breach']['starts']==42
    assert all(t in REPORT.read_text() for t in ['27 个起点','25 个起点','30 个起点','419 对','230 条','72 个起点'])
    assert x.sha(O/'INVALID_DRAFT.txt')=='b5727a7f4e23736eef5812a4003238cf93dcfd3745117ca68086084ac695e327'
    return [list(q) for q in sorted(ids)]
def plan(g,stack):
    assert not PLAN.exists();ids=certificates(g);pins={}
    for key in ['REGISTRATION','AUDIT_PLAN','PREFIX_PLAN','FIGURE_PLAN']:pins.update(get(key)['pins'])
    for f in files():assert pins.setdefault(rel(f),x.sha(f))==x.sha(f)
    verify(pins,g);check(g)
    x.write(PLAN,dict(pins=pins,retired=ids,prior_status=x.sha(STATUS),seconds=120,**x.identity(),**BASE))
    print('planned',len(pins),len(ids),x.sha(PLAN))
def ledger(f,pins):
    with f.open('x') as out:
        for k,h in sorted(pins.items()):out.write(h+'  '+k+'\n')
    subprocess.run(['sha256sum','--quiet','-c',str(f)],check=True,timeout=60,cwd=x.ROOT)
def seal(g,stack):
    plan=x.read(PLAN);ids=certificates(g);assert ids==plan['retired'];ids.append(retired(plan))
    pins=plan['pins'];verify(pins,g);assert {rel(f) for f in files()}-set(pins)=={rel(PLAN)}
    prior=STATUS.read_bytes();assert hashlib.sha256(prior).hexdigest()==plan['prior_status']==get('REGISTRATION')['prior_status']
    head=datetime.datetime.now().strftime('%Y-%m-%d %H:%M ')+ENTRY;version=head.encode()+prior
    links=[]
    for folder,txt in [(D,(D/'T1140_SEAL_NOTE.md').read_text()),(STATUS.parent,head),(D,REPORT.read_text()),(D,(D/'T1140_REAR_PROTOCOL.md').read_text()),(D,(D/'T1140_PREFIX_NOTE.md').read_text()),(D,(D/'T1140_AUDIT_CONTINUATION.md').read_text())]:
        for s in re.findall(r'\]\(([^)]+)\)',txt):
            if s.startswith('https://'):continue
            f=(folder/s).resolve()
            assert f.is_relative_to(x.ROOT) and (f.exists() or f in (O/'LOCAL_READBACK.json',O/'RECEIPT.sha256')),s
            links.append(f)
    with (O/'STATUS_ENTRY.md').open('x') as f:f.write(head)
    for f in [PLAN,O/'STATUS_ENTRY.md']:pins[rel(f)]=x.sha(f)
    check(g);ledger(O/'SHA256.txt',pins)
    used=sum(f.stat().st_size for f in files())+len(head.encode())
    assert used+len(version)+65536<get('REGISTRATION')['limits']['bytes']==24*2**20
    a=get('INDEPENDENT');b=get('PREFIX_INDEPENDENT');fig=get('FIGURE')
    ack=dict(status='LOCAL_READBACK_PASS',decision='NO-GO',audit=a['status'],arithmetic=b['status'],gates=a['gates'],files=len(pins),
        sha256_list=x.sha(O/'SHA256.txt'),report_sha=x.sha(REPORT),links=len(links),retired=ids,
        status_before=plan['prior_status'],status_after=hashlib.sha256(version).hexdigest(),bytes_before_receipt=used,budget=24*2**20,
        pairs=2592,episodes=648,lines_per_route=a['profiles']['all']['steps'],windows_per_route=a['profiles']['all']['windows'],
        errors=a['errors'],max_difference=a['max_difference'],prefix_gate=b['gate'],prefix_indicators=b['indicators'],
        contacts=fig['contact'],varied=fig['varied'],retained_failures=sorted(FAILS),
        gpu=get('RESULT')['device'],resources=g.stats(),**BASE,**x.identity())
    x.write(O/'LOCAL_READBACK.json',ack);assert get('LOCAL_READBACK')==ack
    ledger(O/'RECEIPT.sha256',{rel(p):x.sha(p) for p in (O/'LOCAL_READBACK.json',O/'SHA256.txt')})
    assert all(p.exists() for p in links)
    tmp=O/'STATUS.tmp'
    with tmp.open('xb') as h:h.write(version);h.flush();os.fsync(h.fileno())
    assert x.sha(tmp)==ack['status_after'] and x.sha(STATUS)==ack['status_before']
    g.check(True);assert time.monotonic()-g.start<120 and not (O/'STOP').exists()
    os.replace(tmp,STATUS);assert STATUS.read_bytes()==version
    print('sealed',len(pins),len(links),used,x.sha(O/'RECEIPT.sha256'),x.sha(STATUS))


if __name__=='__main__':
    with x.locked(),(R.parent/'.stage_native_exclusive.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);g=x.Guard()
        {'plan':plan,'seal':seal}[sys.argv[1]](g,None)
