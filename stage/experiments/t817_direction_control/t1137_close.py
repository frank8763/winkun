"""Local SHA-256 readback for T1137 and atomic prepend, preserving every prior status byte."""
import datetime,hashlib,re,sys,subprocess,os
from t1137_io import x,O,A,D,E,STATUS,P,run,get,old,rel,verify
REPORT=D/'T1137_HOLD_REPORT.md'
PLAN=O/'CLOSE_PLAN.json'
def check():
    assert subprocess.check_output(['systemctl','--user','show','stage-t1137-hold.service','-p','ActiveState','--value'],text=True).strip()=='inactive'
    assert x.sha(A/'RESULT.json')=='f121e5ea8bf4c7a1dfce731b81899ce778ce99173f8eaa354fcb6524af5ebd0f'
    assert x.sha(A/'INDEPENDENT.json')=='e1b46e4c2d3bb229c8476e1e83b629586e0be549467b5bbbdcf364c5ceef0c8a'
    assert x.sha(A/'PAIRED.json')=='ef42d99b40e32387c7ede3e824bfacf867038b6ac62baf3f260e7493bda622f8'
    e=get('SERVICE_EXIT');assert all(s['overlap_samples']==0 for s in e['sampling'])
    ids=[old(dict(pid=p,ticks=t)) for p,t in e['retired']]
    for n in ['SERVICE_EXIT','analysis/PLAN','analysis/START','analysis/RESULT','analysis/AUDIT_START','analysis/INDEPENDENT','analysis/PAIRED_PLAN','analysis/PAIRED']:ids.append(old(get(n)))
    return sorted({tuple(v) for v in ids})
def files():
    return [f for f in [*O.rglob('*'),*D.glob('T1137*'),*E.glob('t1137*')] if f.is_file()]
def plan(g,stack):
    ids=check()
    pins=get('analysis/PLAN')['pins']
    for p in files():
        assert pins.setdefault(rel(p),x.sha(p))==x.sha(p)
    x.write(PLAN,dict(pins=pins,retired=ids,prior_status=x.sha(STATUS),limit=120,**x.identity(),**x.BASE))
def ledger(file,pins):
    with file.open('x') as out:
        for k,h in sorted(pins.items()):out.write(h+'  '+k+'\n')
    subprocess.run(['sha256sum','--quiet','-c',str(file)],check=True,timeout=60,cwd=x.ROOT)
def close(g,stack):
    a=x.read(PLAN);ids=[list(z) for z in check()];assert ids==a['retired'];ids.append(old(a))
    pins=a['pins'];verify(pins,g)
    assert {rel(p) for p in files()}-set(pins)=={rel(PLAN)}
    pins[rel(PLAN)]=x.sha(PLAN)
    head=datetime.datetime.now().strftime('%Y-%m-%d %H:%M ')+"**T1137 单拍驱动对照独审通过，工程门失败。L 全程达标 10→14，新增 4 条均被原回报排低。R 前碰 26→35。Actor NO-GO。** [报告](day_20261206/global_static_fixed_panel/T1137_HOLD_REPORT.md) · [协议](day_20261206/global_static_fixed_panel/T1137_HOLD_PROTOCOL.md) · [登记](../runs/t817_direction_control/t1137_hold/REGISTRATION.json) · [轨迹](../runs/t817_direction_control/t1137_hold/physical/) · [逐步独审](../runs/t817_direction_control/t1137_hold/cold/RESULT.json) · [逐对](../runs/t817_direction_control/t1137_hold/analysis/CASES.json) · [独立复算](../runs/t817_direction_control/t1137_hold/analysis/INDEPENDENT.json) · [删失与分项](../runs/t817_direction_control/t1137_hold/analysis/PAIRED.json) · [读回](../runs/t817_direction_control/t1137_hold/LOCAL_READBACK.json) · [SHA-256](../runs/t817_direction_control/t1137_hold/RECEIPT.sha256)\n\n已见 8 个 TRAIN 族 64 卡共 128 对。第 601–700 步只延续驱动，首拍多前进中位 5.214 mm。新增 180,563 步。旧前碰 58 条均未消除，新增 9 条全在 R。后方破线 56→45，6 条确认恢复、5 条转删失。窄组 15 张自然后碰卡两个方向均全部转前碰，宽组 L 救回 7/13。L 与 R 均丢失全部 4 条自然达标。9 对接触差异原回报偏碰 2 对，等长无碰达标变化 6 对错选 4 对。指令与查询各 1,839 条均未超距，原行为、风险、Q、回报方向和工程门仍未过。固定反事实，零拟合、优化器和 Actor 更新，闭环收益未测。服务已退，远端未核。\n\n下一候选只在 T1137 全部配对的共同可见步分解首拍与恢复冻结控制后的前后净空、破线时刻和执行差。核窄组风险何时出现，4 条改善和 2 条退化在首拍是否已可辨。先查同类证据再独立登记，保持删失和全部对照。未登记后续任务，不重启 T1137、不发新布局或动作条件车姿验证、不训练。\n\n"
    prior=STATUS.read_bytes();complete=head.encode()+prior
    assert hashlib.sha256(prior).hexdigest()==a['prior_status']==x.read(P)['prior_status']
    with (O/'STATUS_ENTRY.md').open('x') as f:f.write(head)
    pins[rel(O/'STATUS_ENTRY.md')]=x.sha(O/'STATUS_ENTRY.md')
    targets=[(p/k).resolve() for p,txt in [(STATUS.parent,head),(D,REPORT.read_text())] for k in re.findall(r'\]\(([^)]+)\)',txt)]
    assert all(p.is_relative_to(x.ROOT) and (p.exists() or p in (O/'LOCAL_READBACK.json',O/'RECEIPT.sha256')) for p in targets)
    ledger(O/'SHA256.txt',pins)
    used=sum(p.stat().st_size for p in files())+len(head.encode())
    assert used+len(complete)+65536<256*2**20
    v=get('analysis/INDEPENDENT');s=get('analysis/RESULT');c=get('cold/RESULT')
    ack=dict(status='LOCAL_READBACK_PASS',decision='NO-GO',audit=v['status'],engineering=v['engineering'],files=len(pins),
        sha256_list=x.sha(O/'SHA256.txt'),report_sha=x.sha(REPORT),status_before=a['prior_status'],status_after=hashlib.sha256(complete).hexdigest(),
        retired=ids,bytes_before_receipt=used,budget=256*2**20,links=len(targets),physical_steps=c['steps'],prefixes=c['prefixes'],trajectory_queries=c['frames'],
        gpu=s['resources'],case_error=v['case_error'],group_error=v['group_error'],new_layouts=0,resources=g.stats(),**x.identity(),**x.BASE)
    x.write(O/'LOCAL_READBACK.json',ack);assert get('LOCAL_READBACK')==ack
    ledger(O/'RECEIPT.sha256',{rel(p):x.sha(p) for p in [O/'LOCAL_READBACK.json',O/'SHA256.txt']})
    assert all(p.exists() for p in targets)
    temp=O/'STATUS.tmp'
    with temp.open('xb') as f:f.write(complete);f.flush();os.fsync(f.fileno())
    assert x.sha(temp)==ack['status_after'] and x.sha(STATUS)==a['prior_status']
    g.check(True);os.replace(temp,STATUS);assert STATUS.read_bytes()==complete
    print('sealed',len(pins),len(ids),used,x.sha(O/'RECEIPT.sha256'),x.sha(STATUS))
if __name__=='__main__':run(dict(plan=plan,close=close)[sys.argv[1]])
