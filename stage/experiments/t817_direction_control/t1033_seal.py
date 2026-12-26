"""Read-only reconciliation of both completed runs, followed by one receipt and index entry."""
import os,re,fcntl,datetime,shutil,time
import numpy as np
from t1033_report import (s,R,D,H,OUT,PRE,ROOT,REG,E,AUTH,read,write,t,fixed,guard,base,ARMS,_sha,_retired,
                         FIG,FIG2,DOC,NOTE,REC,FIRST,FAIL,packets,ok,ids,NAMES,pairrow,generate,LAB,ci,seq,num)
from t1033_recount import check
from t990_confirm import _ledger,_receipt
FINAL=REC/'LOCAL_READBACK.json'
INDEX=ROOT/'stage/docs/RESEARCH_STATUS.md'
def links(f):
    targets=re.findall(r'\]\(([^)]+)\)',f.read_text())
    for path in targets:
        if path.startswith('https://'):continue
        q=(f.parent/path).resolve()
        assert q.is_relative_to(ROOT) and q.is_file() and q.stat().st_size>0,q
    return len(targets)
def verify():
    a,rows,info,fit,phys,env=packets()
    assert not FINAL.exists() and not (REC/'EXIT_AND_HASH.json').exists()
    assert info['physics']==info['actor_updates']==a['actor_updates']==0
    assert time.time_ns()-info['start_ns']<3600*10**9
    reg=read(REG)
    assert _retired(reg['service_pid'],reg['service_ticks']) and _receipt(H,REG,guard)==info['physical_receipt']
    assert _sha(REG)=='a27c0cb9fd3eff1e3e0c58ac886c0a815e58ceb1d6d6815f55a68706b26c32e7'
    s.leases.verify_inputs(info)
    for j,(k,v) in enumerate(reg['inputs'].items()):
        if j%64==0:guard()
        assert _sha(ROOT/k)==v,k
    assert _sha(REC/'RESULT.json')=='7e2dfa826eba88d7fe454e8091795bfd055f73f1ac714d591a79674916c615ff'
    assert _sha(REC/'END.json')=='b8fc0077a69cb324c0e9b20c9cb185639eac1eaeda5e4ab985213556ba48dab5'
    assert read(REC/'END.json')['segments_sha']==_sha(REC/'SEGMENTS.json')
    assert read(REC/'START.json')['inputs']==_sha(FAIL)
    assert read(FIRST/'START.json')['inputs']==_sha(FIRST/'FAILURE_READBACK.json')
    for f in [FIRST/'FAILURE_READBACK.json',FAIL,PRE/'LOCAL_READBACK.json']:t.check_receipt(f)
    n=0
    for p,auth,jobs,ledger in [(H,REG,58,info['ledgers']),(OUT,AUTH,56,a['ledger'])]:
        guard()
        records=list(p.rglob('START.json'))
        assert len(records)==jobs and not (p/'STOP').exists()
        for f in records:
            rec=read(f);n+=1
            assert rec['auth']==_sha(auth) and _retired(rec['pid'],rec['ticks'])
            assert rec['cpu'] in reg['cpus']
            if f.parent==OUT/'check':
                assert not (f.parent/'END.json').exists() and (f.parent/'FAILED.json').is_file()
            else:assert read(f.parent/'END.json')['state']=='PASS'
        for role,l in ledger.items():
            u=read(p/role/'SAMPLING.json');assert u['pauses']==u['resumes'] and l==_ledger(p/role,u)
    for p in [FIRST,REC]:
        v=read(p/'START.json');assert v['cpu']==14 and _retired(v['pid'],v['ticks']) and v['physics']==v['forecasts']==v['fits']==0
    assert not list(H.rglob('FAIL*')) and not (REC/'FAILED.json').exists() and (FIRST/'FAILED.json').exists()
    assert n==114 and a['totals']==phys['totals'] and phys['geometry_rechecked']>0
    assert a['totals']['steps']+a['auxiliary']<=4838400 and a['auxiliary']==537600
    phases=['train_read/END.json','FROZEN.json','fit/END.json','test_read/START.json','test_read/END.json','FORECAST.json','forecast/END.json','read/START.json','read/END.json','check/START.json']
    times=[(OUT/f).stat().st_mtime_ns for f in phases]
    assert times==sorted(times) and times[1]<times[3] and times[5]<times[7]
    pred=read(OUT/'FORECAST.json')
    assert pred['frozen']==fit['frozen']==_sha(OUT/'FROZEN.json')
    assert pred['test_sha']==_sha(OUT/'test_read/RESULT.json') and _sha(OUT/'FORECAST.json')==s.end('forecast')['sha']
    assert read(OUT/'FROZEN.json')['train_sha']==_sha(OUT/'train_read/RESULT.json')
    assert a['independent']==check(a,rows,pred['predictions'])
    assert len(rows)==128 and all(len(x['arms'])==4 for x in rows)
    assert a['first_check']=='FAILED' and a['state']=='INDEPENDENT_RECONCILIATION_PASS'
    prior=s.end('read')
    for v in a['changes']:
        j=ARMS.index(v['arm'])
        u=prior[v['i']]['arms'][j]
        assert v['who']==u['contact']==0 and v['segment']=='future' and v['mm']==1000*u['future'][0]
        u['future'][0]=0.
    assert prior==rows
    groups=a['speed']['groups']
    for group in groups:
        for k in range(4):assert len(set(rows[i]['arms'][k]['prefix05'] for i in group))==1
        assert any(all(rows[i]['arms'][j]['clear'] or not (rows[i]['arms'][1]['clear'] or rows[i]['arms'][2]['clear']) for i in group) for j in (1,2))
    for task,ref in a['risk'].items():
        assert len(ref['valid'])==128 and not ref['missing']
        for k,x in ref['metrics'].items():
            assert sorted(sum((x[t] for t in ['correct','opposite','missed','tied','spurious']),[]))==list(range(128))
    assert a['physical_gate']==dict(support=True,original_gain=True,overall=False,no_new_front=False,no_new_rear=True,no_loss=False,timeouts=True,boundary=True)
    assert a['risk']['late']['criteria']==dict(coverage=True,tie_support=True,tie_accuracy=False,changes=False,keep=False,false_both=True,mae=False)
    m=a['mechanics'];assert m['passed']==[False,False,False,True] and m['strict']==False
    assert len(m['valid'])==16 and len(m['same_sign'])==16
    for contrast in m['contrasts']:
        ratios=[v['absolute'][1][2]/contrast['blocks'][0]['absolute'][1][2] for v in contrast['blocks']]
        assert (ratios[3]<.2 and min(ratios[1:3])>=.2)
    for path,doc in zip((DOC,NOTE),generate()):
        assert doc==path.read_text() and '__' not in doc and 'nan' not in doc.lower().split()
        count=0
        for line in doc.splitlines():
            if line.startswith('|'):
                if not count:count=line.count('|')
                assert count==line.count('|'),line
            else:count=0
    cn=DOC.read_text();en=NOTE.read_text()
    assert all(pairrow(k,v) in cn for k,v in a['paired'].items())
    for j,k in enumerate(ARMS):
        v=a['by_arm'][k]
        assert f"|{LAB[j]} {NAMES[j]}|{v['arrival']}|{v['clear']}|{v['arrival']-v['clear']}|{v['front']}|{v['rear']}|{v['timeout']}|{v['boundary']}|0|{v['steps']:,}|" in cn
        u=a['tables']['original_rear']
        assert f"|{LAB[j]}|{v['arrival']}|{v['clear']}|{v['arrival']-v['clear']}|{v['front']}|{v['rear']}|{v['timeout']}|{v['boundary']}|{u['safe'][j]}|{u['front'][j]}|" in en
    assert all(f"|L{r['i']:02d}|" in cn.split('## 附表')[-1] for r in rows)
    from PIL import Image
    for f in (FIG,FIG2):
        with Image.open(f) as img:
            assert img.size==(2088,1065)
            img.verify()
    scripts=sorted(E.glob('t103[23]_*.py'))+sorted(E.glob('t103[23]_*.sh'))
    docs=sorted(D.glob('T103[23]_*'))
    link_counts={base.pin(f):links(f) for f in docs if f.suffix=='.md'}
    sizes={p.name:sum(f.stat().st_size for f in p.rglob('*') if f.is_file()) for p in [H,OUT,FIRST,REC]}
    sizes['scripts_docs']=sum(f.stat().st_size for f in scripts+docs)
    assert sizes[H.name]<940*2**20 and sum(sizes.values())-sizes[H.name]+2**20<84*2**20
    assert sum(sizes.values())+2**20<2**30 and shutil.disk_usage(R).free>40*2**30
    return (sizes,link_counts,scripts,docs,env,phases,times,info,reg,a)
def seal():
    sizes,link_counts,scripts,docs,env,phases,times,info,reg,a=verify()
    write(REC/'EXIT_AND_HASH.json',dict(state='INDEPENDENT_RECONCILIATION_PASS',bytes_before_close=sizes,bytes_max=2**30,checked_links=link_counts,
        physical_processes=58,audit_processes=56,reconciliation_processes=2,first_check='FAILED',first_forensic='FAILED',retired_service_pid=reg['service_pid'],retired_service_ticks=reg['service_ticks'],
        ledger=env,remote=False,pre_index_sha256=_sha(INDEX),timing_order=dict(zip(phases,times)),physical_inputs=len(reg['inputs']),
        unique_inputs=len(set(reg['inputs'])|set(info['inputs'])),trials=512,cloned_windows=384,independent=a['independent']))
    files=[*scripts,*docs,H/'LOCAL_READBACK.json',*sorted(f for p in (OUT,FIRST,REC) for f in p.rglob('*') if f.is_file())]
    t.receipt(files,FINAL)
    print('LOCAL_SHA256_READBACK_PASS',len(files),_sha(FINAL),sizes,env,link_counts,flush=True)
def index():
    a,rows,info,fit,phys,env=packets()
    for p in [H,REC]:
        guard();t.check_receipt(p/'LOCAL_READBACK.json')
    receipt=read(REC/'EXIT_AND_HASH.json')
    assert receipt['pre_index_sha256']==_sha(INDEX)
    old=INDEX.read_bytes();stamp=datetime.datetime.now().strftime('%Y-%m-%d %H:%M')
    assert b'T1033_TEMPORAL_RESULTS.md' not in old
    nav='day_20261206/global_static_fixed_panel';run='../runs/t817_direction_control'
    p=a['paired']['1_2'];m=a['mechanics'];u=a['tables']['original_rear'];z=a['tables']['all'];T=a['totals'];w=a['risk'];sp=a['speed']
    o=w['late']['metrics']['split'];b=w['late']['metrics']['temporal']
    def series(k):return '、'.join(map(str,z[k]))
    text=f"""{stamp} **T1032–T1033 已独立收尾。速度方向存在不可辨分支，提前干预 5/8、分段读出 3/7，均未通过。** [逐例报告]({nav}/{DOC.name}) · [速度与结局]({nav}/{FIG.name}) · [镜像和读出]({nav}/{FIG2.name}) · [英文补证]({nav}/{NOTE.name}) · [协议]({nav}/T1032_FACTOR_PROTOCOL.md) · [原失败]({run}/t1033_evidence/check/FAILED.json) · [取证中止与更正]({nav}/T1033_ACCOUNTING_CORRECTION.md) · [独立汇总]({run}/t1033_accounting/RESULT.json) · [退出和核对]({run}/t1033_accounting/EXIT_AND_HASH.json) · [收据]({run}/t1033_accounting/LOCAL_READBACK.json)。

16 个新布局、128 起点、512 条正式记录 {T['steps']:,} 步、384 短窗 {a['auxiliary']:,} 步。C/B/A/U 安全到达 {series('safe')}，后碰 {series('rear')}，前碰 {series('front')}，超时、越界、缺测均 0。原后碰 {u['n']} 例中 B/A 达标 {u['safe'][1]}/{u['safe'][2]} 例，全体 B → A 新增 {len(p['gain'])}、损失 {len(p['loss'])}，净增区间 {ci(p['safe_ci'])} 个百分点。新增前碰 {ids(p['extra_front'])}。同输入方向翻转 {len(sp['reversal'])}/32 组，涉及 {sp['reversal_layouts']} 布局，至少错 {sp['directional_floor']}/{sp['nonzero']}，跨线反向 0 组。整段镜像相对残差通过，逐步严格镜像失败。晚期真平局识别 {len(o['tied'])} → {len(b['tied'])}/21，非平局正确 {len(o['correct'])} → {len(b['correct'])}/107，双达标保留 {len(o['kept'])} → {len(b['kept'])}/44，A 误放 {len(o['unsafe_release'])} → {len(b['unsafe_release'])}。保留原分人，真实 Actor 更新 0，无新增策略闭环证据。未加相机、全场、外验、晋升、推送或投稿。

原 check 将接触末帧置零仍留下前一拍负值，首份取证含末帧比较也中止。两次失败保留。独立收尾从原件按预定碰撞身份归零 {len(a['changes'])} 个未来段，未重跑仿真、拟合或预测。16 名 Stage 工人，干预分两批。让行及恢复各 {env['pauses']} 次，Phase 只读资源元数据。空闲 GPU 复算 QR 和重抽。服务、114 个登记阶段及工人、两次收尾进程核退出。去重输入 {receipt['unique_inputs']:,} 个。本地收据 SHA-256 为 {_sha(FINAL)}。远端未核。

"""
    for link in re.findall(r'\]\(([^)]+)\)',text):assert (INDEX.parent/link).is_file()
    tmp=INDEX.with_name('.T1033_status.new')
    with tmp.open('xb') as stream:stream.write(text.encode()+old)
    tmp.chmod(INDEX.stat().st_mode&0o777)
    assert old==INDEX.read_bytes()
    os.replace(tmp,INDEX)
    assert INDEX.read_bytes()==text.encode()+old
    print(_sha(INDEX),_sha(FINAL))
if __name__=='__main__':
    import sys
    with (R/'.stage_writer.lock').open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);guard()
        assert sys.argv[1] in ('seal','index')
        if sys.argv[1]=='seal':seal()
        else:index()
