"""Metadata-only T1144 close. Freeze all inputs and verify local hashes before status installation."""
import datetime,hashlib,os,re,sys,time,subprocess
from t1144_io import x,R,D,E,O,BASE,REG,STATUS,PRIOR,run,check,get,retired,verify,rel,services
REPORT=D/'T1144_SINGLE_REPORT.md';PLAN=O/'CLOSE_PLAN.json'
ENTRY="**T1144 的 960 对单拍记录中，0 对同时满足六帧、提前一拍、完整窗及两端同拍支持。12 个快速后碰起点唯一及时的六帧决策是 k=5，但 12 次接触均早于窗末。Actor NO-GO。** [报告](day_20261206/global_static_fixed_panel/T1144_SINGLE_REPORT.md) · [协议](day_20261206/global_static_fixed_panel/T1144_SINGLE_PROTOCOL.md) · [登记与原件路径](../runs/t817_direction_control/t1144_single/REGISTRATION.json) · [逐对](../runs/t817_direction_control/t1144_single/CASES.json) · [结果](../runs/t817_direction_control/t1144_single/RESULT.json) · [独审](../runs/t817_direction_control/t1144_single/INDEPENDENT.json) · [读回](../runs/t817_direction_control/t1144_single/LOCAL_READBACK.json) · [收据](../runs/t817_direction_control/t1144_single/RECEIPT.sha256)\n\n8 族 32 张已见 TRAIN 卡，480 条封存轨迹，N4 与 N6 共享 B0。原四个动作的近邻全来自 k=5，实测分叉均在 k=4 或 6。k=5 自然入口 32/32 及时，20/32 窗完整，B4 仅一条同拍邻居，直线段覆盖和真实同前缀替代均为 0/32。12 个快速后碰距首次失守仅余 234–298 ms，再等一拍只余 34–98 ms。两批自然前缀 156 对碰撞差异的 G 全偏向碰撞臂，三批 48 对无碰达标差异的 G 全偏向未达标臂。零新增仿真、策略查询、辅助拟合、Actor 更新，闭环收益未测。后碰检出 1/6、Q 排序 884/972、原行为 44/837 超距、同拍支持、方向冲突和工程门未过。远端未核。\n\n下一候选先查 T1095、T1097、T1098、T1139、T1140 的标签和风险集实现。若未有等价核验，另行预注册无拟合的三段竞争风险标签与概率守恒检查。用 T1144 自然 k=5 快速后碰 12 条和慢速 2 条做窗内外控制，隔离未来强制动作，完整回归及主 Brier 掩码不得改变。不筛掉短窗、不用已见开发作留出、不启动 k=5 B4 采集或 Actor。下一项未登记，禁止重跑本项。\n\n"
def files():
    return sorted(p for p in [*O.rglob('*'),*D.glob('T1144*'),*E.glob('t1144*')] if p.is_file())
def links():
    found=set()
    for folder,body in [(STATUS.parent,ENTRY)]+[(D,p.read_text()) for p in D.glob('T1144*.md')]:
        for k in re.findall(r'\]\(([^)]+)\)',body):
            if k.startswith('https://'):continue
            path=(folder/k).resolve()
            assert path.is_relative_to(x.ROOT) and (path.is_file() or path in [O/'RECEIPT.sha256',O/'LOCAL_READBACK.json',O/'SHA256.txt']),k
            found.add(rel(path))
    return sorted(found)
def validate(g):
    check(g);keys='REGISTRATION START RESULT AUDIT_START INDEPENDENT'.split()
    ids=sorted(set(tuple(retired(get(k))) for k in keys))
    h=lambda k:x.sha(O/(k+'.json'))
    assert h('REGISTRATION')=='3438ead3562591853077796921c26a7d01cbee9d41cf16da2a3015906811d8a5'
    assert h('RESULT')=='d54ddfb73ddaedd55f51155b27f67548692673df14a15fb69bfa1dc354efc2ec'
    assert h('INDEPENDENT')=='68df10d808b76a07e28335555b067331c81da587d7c701f1a4f230d899a56f28'
    for k in keys:assert all(get(k)[a]==b for a,b in BASE.items())
    r=get('RESULT');a=get('INDEPENDENT');s=get('AUDIT_START')
    assert r['reg']==get('START')['reg']==s['reg']==h('REGISTRATION') and h('RESULT')==s['result']
    assert r['start']==h('START') and a['start']==h('AUDIT_START') and r['cases']==h('CASES')==s['cases']
    assert a['status']=='PASS_INDEPENDENT_RECONSTRUCTION' and r['status']=='COMPLETE' and r['summary']==a['summary']
    assert r['lines']==a['lines']==669350 and r['frames']==a['frames']==6792 and a['loo']==r['loo']==.0618029965255788
    assert max(a['clock_error'],r['clock_error'])<1.75e-13 and a['case_error']<1.43e-14 and r['peak_bytes']>0
    m=a['summary'];assert m['gates']==dict(rear=False,joint=False,N5=False) and m['matches']==0
    data=get('CASES');z=data['arms'];assert len(z)==544 and len(data['pairs'])==992 and len(data['alternatives'])==32
    for tag,raw,diff,kept,passing,correct in [('N4',[320,0,0,0,0,0,0],76,0,0,0),('N6',[320,320,320,200,170,170,0],80,4,16,0),
                                               ('F6',[320,320,320,247,239,239,0],28,14,16,10)]:
        u=m[tag]['groups'];e=u['all'];c=u['contact']
        assert e['n']==e['individual'][5]==320 and e['funnel']==raw and e['global_line']==96 and e['same_line']==0
        assert c['n']==diff and c['funnel'][4]==kept and c['G']==[correct,0,diff-correct]
        assert u['clear']==u['clear_free'] and u['clear']['funnel'][4]==passing and u['clear']['G']==[0,0,16]
        for b,count in enumerate([5,3,2,1],1):
            assert all(q['support']['indices']==[5] and q['support']['global_n']==count and q['support']['same_n']==0 for k,q in z.items() if k.startswith(tag) and k.endswith(str(b)))
    for tag,kept in [('N4',2),('N6',1)]:
        assert m[tag]['arms']['4']['from_rear']==dict(pass50=0,rear=kept,timeout=14-kept)
    e=m['N5']['groups']['all']
    assert e['individual']==[32,32,32,32,20,32,32] and e['shared']==32 and e['same_line']==e['global_line']==e['exact']==0
    assert all(v['support']['families']==['T1097-F0032'] and v['support']['same_n']==1 and abs(v['support']['minimum']-.032690)<.0000005 for k,v in z.items() if k.startswith('N5') and k.endswith('4'))
    rear={k:v for k,v in z.items() if k.startswith('N5') and k.endswith('0') and v['end']=='rear'}
    fast=[v for k,v in rear.items() if 'V1' in k];slow=[v for k,v in rear.items() if 'V0' in k]
    assert len(fast)==12 and len(slow)==2 and all(v['early'] and not v['full'] and v['hit']==1 for v in fast)
    assert all(v['full'] and v['hit']==0 for v in slow)
    assert sorted((v['lead']+500,v['steps']) for v in slow)==[(723,894),(737,899)]
    assert [min(v[k] for v in fast) for k in ['lead','steps']]==[117,711] and [max(v[k] for v in fast) for k in ['lead','steps']]==[149,792]
    assert all(v['steps']%100!=0 and min(x for x in v['first'] if x is not None)==v['lead']+500 for v in rear.values())
    p,q=[z['N6:T1109-F0004-W0-V1-B'+b] for b in '04']
    assert [p['lead'],p['steps'],q['steps'],q['end']]==[17,711,1800,'timeout']
    assert [round(v*1000,2) for v in q['whole_min']]==[15.16,3.72] and [round(v['G'],2) for v in (p,q)]==[-10.47,-75.33]
    assert all(t in REPORT.read_text() for t in ['0/32','117–149','156 对','20/32','1/6','884/972','44/837','Actor NO-GO','远端未核'])
    pins=get('REGISTRATION')['pins'];assert len(pins)==1546 and len(get('REGISTRATION')['retired_predecessors'])==91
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
        sha256_list=x.sha(O/'SHA256.txt'),report_sha=x.sha(REPORT),lines_per_route=a['lines'],frames_per_route=a['frames'],
        episodes=480,cards=32,pairs=960,families=8,N5_full=20,N5_timely=32,N5_matching_B4=0,
        case_error=a['case_error'],clock_error=a['clock_error'],same_index_pairs=0,
        gpu=dict(uuid=v['gpu_uuid'],endpoints=544,segments=992,peak_bytes=v['peak_bytes'],own_remaining=str(v['pid']) in gpu),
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
