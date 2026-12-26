"""Append-only T1141 report and provenance readback."""
import datetime,os,hashlib,sys,subprocess,re
from t1141_finish import x,R,D,E,O,BASE,REG,STATUS,PRIOR,FAIL,services,retired,rel,get,verify,check,run
REPORT=D/'T1141_OVERLAP_REPORT.md';PLAN=O/'CLOSE_PLAN.json'
ENTRY="**T1141 32/32 张窄间距卡出现四种组合同时对前人低于 50 mm。自然后碰的 15 张距交回 162–336 ms，事后扣项解释 15/15 个方向但改变 28/113 个对照排序。Actor NO-GO。** [报告](day_20261206/global_static_fixed_panel/T1141_OVERLAP_REPORT.md) · [图](../runs/t817_direction_control/t1141_overlap/overlap.png) · [协议](day_20261206/global_static_fixed_panel/T1141_OVERLAP_PROTOCOL.md) · [登记与路径](../runs/t817_direction_control/t1141_overlap/REGISTRATION.json) · [逐卡表](../runs/t817_direction_control/t1141_overlap/CASES.json) · [主结果](../runs/t817_direction_control/t1141_overlap/RESULT.json) · [独审](../runs/t817_direction_control/t1141_overlap/INDEPENDENT.json) · [事后登记](day_20261206/global_static_fixed_panel/T1141_COMPONENT_NOTE.md) · [分项](../runs/t817_direction_control/t1141_overlap/COMPONENTS.json) · [分项复算](../runs/t817_direction_control/t1141_overlap/COMPONENT_INDEPENDENT.json) · [制图接续](day_20261206/global_static_fixed_panel/T1141_FIGURE_CONTINUATION.md) · [读回](../runs/t817_direction_control/t1141_overlap/LOCAL_READBACK.json) · [收据](../runs/t817_direction_control/t1141_overlap/RECEIPT.sha256)\n\n仅 T1137 已见 TRAIN 8 族 64 卡，四条各自实测，128 对同前缀 B/H。窄组自然后碰 15 张的前方共同缺口 29.18–39.17 mm，最早单臂失守中位第 698 步，四条同时前方失守中位第 837 步。宽组自然后碰 13 张未见共同前方失守。全部 10 张四条皆失守却无同刻联合失守的卡均为宽组且观察完整。安全步数对达标变化仍只判对 3/6，误报 88/122。预注册算术扣项未过。4 次等长后方改善的回报反向主要来自恢复后的接近项，2 次新增前碰偏碰来自额外尾段。事后分解依赖双方未来，不能改奖励、充作 Q、选臂或宣称冲突已解。风险、Q、动作支持和工程门未过。零新增物理、查询、拟合或 Actor 更新，闭环收益未测。远端未核。\n\n下一候选先核已有工作与登记，仅用已见 TRAIN 对齐第 600、700 步及四条首次共同前方失守的几何和执行器，核何时应更早干预、前后净空分别受何部件限制。与 T1125、T1126 和 T1131–T1135 查重，保留宽组、自然无后碰及早失守对照，先确认能排除什么再登记。另可对固定的事后扣项做 N/L/R 三角可加性与排序反例检验。未登记新实验，不重启 T1141，不读开发或留出、不发新布局或 Actor。\n\n"
def files():
    return [p for p in [*O.rglob('*'),*D.glob('T1141*'),*E.glob('t1141*')] if p.is_file()]
def digest(k):return x.sha(O/(k+'.json'))
def links():
    seen=[]
    for d,body in [(STATUS.parent,ENTRY)]+[(D,q.read_text()) for q in D.glob('T1141*.md')]:
        for s in re.findall(r'\]\(([^)]+)\)',body):
            if s.startswith('https://'):continue
            p=(d/s).resolve()
            assert p.is_relative_to(x.ROOT) and (p.exists() or p in (O/'RECEIPT.sha256',O/'LOCAL_READBACK.json')),s
            seen.append(p)
    return seen
def validate(g):
    check(g);ids=set();pins={}
    expect={'REGISTRATION':'722323628b0c2930cd506654159fdf7f9b6f5843eb0cb9ecf4983f5f58735e34',
       'RESULT':'09d4d30e444075cfdbf5720fa345ffec57e2e1371161ad849c354faf6612c26c',
       'INDEPENDENT':'42a69a13fb6bb416b19dacf3d7497e7875b3110a5fdfcac76f00e159ccfcb313',
       'COMPONENTS':'73cd7e9a3cab1b0cc62caa5458b03bb2b13396a738bb3dd800db26adaa3681d8',
       'COMPONENT_INDEPENDENT':'f413da63bd69b7cc4e4184c86ee31dad54e6425b94e4a0970ee35a025a086559',
       'FIGURE_CONTINUATION':'99f0475f8245a4cc08b6cb63d2f32e6d50ff21f450b258131714043ffca680a4',
       'FIGURE':'a6f9c6d97e740b3c89f85d50c4e47fe499e6258d7b180df5d333c43f165b1f98'}
    for k,h in expect.items():assert digest(k)==h,k
    for k in 'REGISTRATION START RESULT AUDIT_START INDEPENDENT COMPONENT_PLAN COMPONENT_START COMPONENTS COMPONENT_AUDIT_START COMPONENT_INDEPENDENT FIGURE_PLAN FIGURE_CONTINUATION FIGURE'.split()+[FAIL.stem]:
        q=get(k);ids.add(tuple(retired(q)))
        assert q['cpu']==[14] and all(q[key]==v for key,v in BASE.items()),k
        for key,v in q.get('pins',{}).items():assert pins.setdefault(key,v)==v,key
    verify(pins,g)
    for key,row in [
       ('REGISTRATION','START.reg RESULT.reg AUDIT_START.reg'),('START','RESULT.start'),('CASES','RESULT.cases AUDIT_START.cases'),
       ('RESULT','AUDIT_START.result'),('AUDIT_START','INDEPENDENT.start'),('COMPONENT_PLAN','COMPONENT_START.plan COMPONENT_AUDIT_START.plan'),
       ('COMPONENT_START','COMPONENTS.start'),('COMPONENTS','COMPONENT_AUDIT_START.source'),
       ('COMPONENT_AUDIT_START','COMPONENT_INDEPENDENT.start'),('FIGURE_PLAN','FIGURE.plan')]:
        for part in row.split():
            target,key2=part.split('.');assert get(target)[key2]==digest(key),part
    a=get('INDEPENDENT');b=get('COMPONENT_INDEPENDENT');v=get('RESULT');w=get('COMPONENTS');f=get('FIGURE')
    assert a['status']=='PASS_INDEPENDENT_RECONSTRUCTION' and b['status']=='PASS_ALGEBRA'
    assert [a[k] for k in ('lines','pair_steps','card_steps')]==[368060,103763,48407] and a['summary']==v['summary']
    assert a['case_error']<1e-8 and a['clock_error']<1e-10 and b['error']<1e-8 and b['cards']==64 and b['pairs']==128
    assert a['tests']==v['tests']==10 and len(get('CASES'))==64 and len(w['rows'])==128
    assert a['summary']['gates']==dict(front=True,front900=True,U=False,subtract=False)
    cards=a['summary']['cards'];s=a['summary']['pairs']
    def counts(d,ks):return [d.get(k,0) for k in ks.split()]
    assert counts(cards['all'],'cards F R J no_pass no_pass_no_J short')==[64,38,0,38,48,10,36]
    assert counts(cards['narrow'],'F F_window short')==[32,32,32]
    assert counts(cards['narrow_rear'],'cards F F_window F_feedback_short')==[15,15,15,3]
    assert counts(cards['wide_rear'],'cards F J no_pass short')==[13,0,0,6,0]
    assert counts(s,'pairs U_correct U_false extra_false unknown short_window short_positive shared_F shared_R shared_J')==[128,3,88,85,0,32,32,90,45,112]
    assert counts(s,'pass_G_1 pass_subtract_1 contact_G_1 contact_subtract_1')==[2,4,7,7]
    c=b['summary'];assert c['profiles']==w['summary']['profiles'] and c['explanation'] and not c['preserves']
    assert c['complete_no_J']==c['no_J_no_pass']==10 and c['ranges']['narrow_rear']['F']==[781,837,868]
    assert counts(c['profiles']['all'],'event G1 D1 control flip margin_G1 margin_D1')==[15,9,15,113,28,24,41]
    assert counts(c['profiles']['both_breach'],'n flip')==[45,21] and counts(c['profiles']['both_contact'],'n flip')==[58,7]
    assert abs(c['low']['D']-0.3888134109807)<1e-8 and v['device']['samples']==64
    for k in ['png','svg']:assert f[k]==x.sha(O/('overlap.'+k))
    assert len(f['returns'])==6 and len(f['timing_ms_and_deficit_mm'])==15
    for needle in ['32 张窄间距卡','162–336 ms','28 对改变原排序','3/6','88 对','NO-GO','远端未核']:assert needle in REPORT.read_text(),needle
    check(g)
    return pins,[list(z) for z in sorted(ids)],links()
def plan_seal(g):
    assert not PLAN.exists()
    pins,ids,l=validate(g)
    for p in files():assert pins.setdefault(rel(p),x.sha(p))==x.sha(p)
    verify(pins,g);check(g)
    x.write(PLAN,dict(pins=pins,retired=ids,prior_status=PRIOR,seconds=120,**x.identity(),**BASE))
    print('planned',len(pins),len(ids),len(l),x.sha(PLAN))
def ledger(path,pins):
    with path.open('x') as h:
        for k,v in sorted(pins.items()):h.write(v+'  '+k+'\n')
    subprocess.run(['sha256sum','--quiet','-c',str(path)],check=True,timeout=60,cwd=x.ROOT)
def seal(g):
    q=x.read(PLAN);_,ids,l=validate(g);assert ids==q['retired'];ids.append(retired(q))
    pins=q['pins'];verify(pins,g);assert {rel(p) for p in files()}-set(pins)=={rel(PLAN)}
    old=STATUS.read_bytes();assert hashlib.sha256(old).hexdigest()==q['prior_status']==PRIOR
    head=datetime.datetime.now().strftime('%Y-%m-%d %H:%M ')+ENTRY;version=head.encode()+old
    with (O/'STATUS_ENTRY.md').open('x') as f:f.write(head)
    for p in [PLAN,O/'STATUS_ENTRY.md']:pins[rel(p)]=x.sha(p)
    check(g);ledger(O/'SHA256.txt',pins)
    used=sum(p.stat().st_size for p in files())+len(head.encode())
    assert used+len(version)+65536<get('REGISTRATION')['limits']['bytes']==16*2**20
    a=get('INDEPENDENT');b=get('COMPONENT_INDEPENDENT')
    ack=dict(status='LOCAL_READBACK_PASS',decision='NO-GO',audit=a['status'],arithmetic=b['status'],gates=a['summary']['gates'],files=len(pins),
        sha256_list=x.sha(O/'SHA256.txt'),report_sha=x.sha(REPORT),links=len(l),retired=ids,status_before=PRIOR,status_after=hashlib.sha256(version).hexdigest(),
        bytes_before_receipt=used,budget=16*2**20,episodes=256,pairs=128,cards=64,families=8,lines_per_route=a['lines'],pair_steps=a['pair_steps'],card_steps=a['card_steps'],
        case_error=a['case_error'],clock_error=a['clock_error'],arithmetic_error=b['error'],post_hoc=b['summary']['profiles']['all'],
        preserves=b['summary']['preserves'],retained_failure=FAIL.name,gpu=get('RESULT')['device'],resources=g.stats(),**BASE,**x.identity())
    x.write(O/'LOCAL_READBACK.json',ack);assert get('LOCAL_READBACK')==ack
    ledger(O/'RECEIPT.sha256',{rel(p):x.sha(p) for p in (O/'LOCAL_READBACK.json',O/'SHA256.txt')})
    assert all(p.exists() for p in l)
    tmp=O/'STATUS.tmp'
    with tmp.open('xb') as h:h.write(version);h.flush();os.fsync(h.fileno())
    assert x.sha(tmp)==ack['status_after'] and x.sha(STATUS)==ack['status_before']
    g.check(True);assert time.monotonic()-g.start<120 and not (O/'STOP').exists()
    os.replace(tmp,STATUS);assert STATUS.read_bytes()==version
    print('sealed',len(pins),len(l),used,x.sha(O/'RECEIPT.sha256'),x.sha(STATUS))
if __name__=='__main__':run({'plan':plan_seal,'seal':seal}[sys.argv[1]])
