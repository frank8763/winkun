"""Read-only reconciliation of both completed runs, followed by one receipt and index entry."""
import os,re,fcntl,datetime,shutil,time
import numpy as np
from t1035_report import (s,R,D,H,OUT,PRE,ROOT,REG,E,AUTH,read,write,t,fixed,guard,base,ARMS,_sha,_retired,
                         FIG,FIG2,DOC,NOTE,packets,ok,ids,NAMES,pairrow,generate,LAB,ci,seq,num)
from t1035_recount import check
from t990_confirm import _ledger,_receipt
FINAL=OUT/'LOCAL_READBACK.json'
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
    assert not FINAL.exists() and not (OUT/'EXIT_AND_HASH.json').exists()
    assert info['physics']==info['actor_updates']==a['actor_updates']==0
    assert time.time_ns()-info['start_ns']<3600*10**9
    reg=read(REG)
    assert _retired(reg['service_pid'],reg['service_ticks']) and _receipt(H,REG,guard)==info['physical_receipt']
    assert _sha(REG)=='806f37ea4b35dbe42b86945f6ac08538d0b045a41eb6a2e13f9cd3a811015712'
    s.leases.verify_inputs(info)
    for j,(k,v) in enumerate(reg['inputs'].items()):
        if j%64==0:guard()
        assert _sha(ROOT/k)==v,k
    n=0
    for p,auth,jobs,ledger in [(H,REG,58,info['ledgers']),(OUT,AUTH,56,a['ledger'])]:
        guard()
        assert not list(p.rglob('FAIL*')) and not (p/'STOP').exists()
        records=list(p.rglob('START.json'))
        assert len(records)==jobs,len(records)
        for f in records:
            rec=read(f);n+=1
            assert rec['auth']==_sha(auth) and _retired(rec['pid'],rec['ticks'])
            assert rec['cpu'] in [*range(8,16),*range(24,32)]
            assert read(f.parent/'END.json')['state']=='PASS'
        for role,l in ledger.items():assert l==_ledger(p/role,read(p/role/'SAMPLING.json'))
    assert n==114 and a['totals']==phys['totals'] and phys['geometry_rechecked']>0
    assert a['totals']['steps']+a['auxiliary']<=2419200
    phases=['train_read/END.json','FROZEN.json','fit/END.json','test_read/START.json','test_read/END.json','FORECAST.json','forecast/END.json','read/START.json','read/END.json','check/START.json']
    times=[(OUT/f).stat().st_mtime_ns for f in phases]
    assert times==sorted(times) and times[1]<times[3] and times[5]<times[7]
    pred=read(OUT/'FORECAST.json')
    assert pred['frozen']==fit['frozen']==_sha(OUT/'FROZEN.json')
    assert pred['test_sha']==_sha(OUT/'test_read/RESULT.json') and _sha(OUT/'FORECAST.json')==s.end('forecast')['sha']
    assert read(OUT/'FROZEN.json')['train_sha']==_sha(OUT/'train_read/RESULT.json')
    assert a['independent']==check(a,rows,pred['predictions'])
    assert _sha(OUT/'check/RESULT.json')=='dd6a152fe59df6a0ccc9a6e26acbabce9fb5db508d0d855fb5c597fe8d5056c2'
    assert a['risk']['early']['missing']==list(range(16)) and all(r['layout']=='ordinary' for r in rows[:16])
    assert rows[48]['arms'][1]['clear'] and not rows[48]['arms'][2]['clear'] and not rows[54]['arms'][1]['clear'] and rows[54]['arms'][2]['clear']
    assert a['risk']['late']['events']['U']['fp']==[13,15] and set(a['risk']['late']['metrics']['temporal']['kept'])-set(a['risk']['late']['metrics']['joint']['kept'])=={13,15}
    assert a['totals']['n']==256 and len(rows)==64 and a['auxiliary']==268800
    for key,k in [('early',5),('late',9)]:
        ref=a['risk'][key]
        assert sorted(ref['valid']+ref['missing'])==list(range(64))
        assert len(ref['criteria'])==k and all(ref['criteria'].values())==ref['strict']
        for v in ref['metrics'].values():
            assert sorted(sum([v[z] for z in ['correct','opposite','missed','tied','spurious']],[]))==list(range(64))
    for key in a['speed']['groups']:
        for j in range(4):assert len({rows[i]['arms'][j]['prefix05'] for i in key})==1
    for i,r in enumerate(rows):
        assert r['arms'][2]['pre']==r['arms'][3]['pre']
        for v in r['arms']:
            assert v['gap']==(np.minimum(v['pre'],v['future']).tolist() if v['future'] else v['pre'])
    for g in range(8):
        for side in [0,1]:
            inds=[g*8+side+2*j for j in range(4)]
            assert all(pred['predictions'][i]['early']==pred['predictions'][inds[0]]['early'] for i in inds)
    for path,doc in zip([DOC,NOTE],generate()):
        assert path.read_text()==doc and '__' not in doc and 'nan' not in doc.lower().split()
        count=0
        for line in doc.splitlines():
            if line.startswith('|'):
                if not count:count=line.count('|')
                assert count==line.count('|'),line
            else:count=0
    cn=DOC.read_text()
    assert all(pairrow(k,v) in cn for k,v in a['paired'].items())
    for j,k in enumerate(ARMS):
        v=a['by_arm'][k]
        assert f"|{LAB[j]} {NAMES[j]}|{v['arrival']}|{v['clear']}|{v['arrival']-v['clear']}|{v['front']}|{v['rear']}|{v['timeout']}|{v['boundary']}|0|{v['steps']:,}|" in cn
    assert all(f"|L{i:02d}|" in cn.split('## 附表')[-1] for i in range(64))
    from PIL import Image
    for f in (FIG,FIG2):
        with Image.open(f) as img:
            assert img.width>=2000 and img.height>=1000
            img.verify()
    scripts=sorted(E.glob('t103[45]_*.py'))+sorted(E.glob('t103[45]_*.sh'))
    docs=sorted(D.glob('T103[45]_*'))+[D/'OVERNIGHT_20261217.md']
    link_counts={base.pin(f):links(f) for f in docs if f.suffix=='.md'}
    sizes={p.name:sum(f.stat().st_size for f in p.rglob('*') if f.is_file()) for p in [H,OUT]}
    sizes['scripts_docs']=sum(f.stat().st_size for f in scripts+docs)
    assert sizes[H.name]<480*2**20 and sizes[OUT.name]+sizes['scripts_docs']+2**20<64*2**20
    assert sum(sizes.values())+2**20<544*2**20 and shutil.disk_usage(R).free>40*2**30
    return (sizes,link_counts,scripts,docs,env,phases,times,info,reg,a)
def seal():
    sizes,link_counts,scripts,docs,env,phases,times,info,reg,a=verify()
    write(OUT/'EXIT_AND_HASH.json',dict(state='PASS',bytes_before_close=sizes,bytes_max=544*2**20,checked_links=link_counts,
        physical_processes=58,audit_processes=56,retired_service_pid=reg['service_pid'],retired_service_ticks=reg['service_ticks'],
        ledger=env,remote=False,pre_index_sha256=_sha(INDEX),timing_order=dict(zip(phases,times)),physical_inputs=len(reg['inputs']),
        unique_inputs=len(set(reg['inputs'])|set(info['inputs'])),trials=256,cloned_windows=192,independent=a['independent']))
    files=[*scripts,*docs,H/'LOCAL_READBACK.json',*sorted(f for f in OUT.rglob('*') if f.is_file())]
    t.receipt(files,FINAL)
    print('LOCAL_SHA256_READBACK_PASS',len(files),_sha(FINAL),sizes,env,link_counts,flush=True)
def index():
    a,rows,info,fit,phys,env=packets()
    for p in [H,OUT]:
        guard();t.check_receipt(p/'LOCAL_READBACK.json')
    receipt=read(OUT/'EXIT_AND_HASH.json')
    assert receipt['pre_index_sha256']==_sha(INDEX)
    old=INDEX.read_bytes();stamp=datetime.datetime.now().strftime('%Y-%m-%d %H:%M')
    assert b'T1035_THRESHOLD_RESULTS.md' not in old
    nav='day_20261206/global_static_fixed_panel';run='../runs/t817_direction_control'
    p=a['paired']['1_2'];m=a['mechanics'];u=a['tables']['original_rear'];z=a['tables']['all'];T=a['totals'];w=a['risk']
    def series(k):return '、'.join(map(str,z[k]))
    e=w['early'];l=w['late'];g=e['group']['events'];o=l['metrics']['temporal'];b=l['metrics']['joint']
    text=f"""{stamp} **T1034–T1035 已独审封存。早期阈值判断{ok(e['strict'])}，晚期联合监督{ok(l['strict'])}。** [中文逐例结果]({nav}/{DOC.name}) · [阈值图]({nav}/{FIG.name}) · [通道与风险图]({nav}/{FIG2.name}) · [英文补证]({nav}/{NOTE.name}) · [事前协议]({nav}/T1034_FACTOR_PROTOCOL.md) · [预测]({run}/t1035_evidence/FORECAST.json) · [独审]({run}/t1035_evidence/check/RESULT.json) · [收据]({run}/t1035_evidence/LOCAL_READBACK.json)。

8 个独立布局、64 个新起点、256 条轨迹 {T['steps']:,} 步和 192 个复制短窗 {a['auxiliary']:,} 步。C/B/A/U 达标 {series('safe')}，前碰 {series('front')}，后碰 {series('rear')}，超时 {T['timeout']}、越界 {T['boundary']}、物理缺测 {a['missing']}，早期特征缺测 {len(e['missing'])}/64。L48 与 L54 同历史下跨线互斥。B → A 新增 {len(p['gain'])}、损失 {len(p['loss'])}。布局侧组新增检出 {len(g['gain']['tp'])}/{len(g['gain']['actual'])}，损失检出 {len(g['loss']['tp'])}/{len(g['loss']['actual'])}，零分母无证据。仅驱动、仅转向、同时交换相对残差依次为 {seq(ok(x) for x in m['passed'][1:])}，严格镜像{ok(m['strict'])}。晚期真平局识别 {len(o['tied'])} → {len(b['tied'])}/{len(l['ties'])}，非平局正确 {len(o['correct'])} → {len(b['correct'])}/{64-len(l['ties'])}，双达标保留 {len(o['kept'])} → {len(b['kept'])}/{len(b['both_safe'])}，A 误放 {len(o['unsafe_release'])} → {len(b['unsafe_release'])}。仅离线读出拟合，Actor 更新 0，未验证训练后闭环效果。

16 名 Stage 工人，暂停、恢复各 {env['pauses']} 次。Phase 仅读资源元数据。GPU 独立 QR 与重抽核对分别为 {fit['gpu']['enabled']}、{a['gpu']['enabled']}。服务和 114 个登记阶段与工人均核退出。去重输入 {receipt['unique_inputs']:,} 件。收据 SHA-256 为 {_sha(FINAL)}。远端未核。按用户授权继续下一轮，直到用户叫停。

"""
    for link in re.findall(r'\]\(([^)]+)\)',text):assert (INDEX.parent/link).is_file()
    tmp=INDEX.with_name('.T1035_status.new')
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
