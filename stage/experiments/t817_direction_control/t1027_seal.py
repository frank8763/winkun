"""Zero-physics final reconciliation. The status index is mutable and kept outside the receipt."""
import os,re,fcntl,datetime,hashlib,math
from pathlib import Path
from t1027_report import (s,R,D,H,OUT,PRE,ROOT,REG,E,AUTH,read,write,t,fixed,guard,base,ARMS,_sha,_retired,
    FIG,DOC,PAPER,dataset,yn,ids)
from t1027_stats import NAMES,MODELS
from t990_confirm import _ledger
FINAL=OUT/'LOCAL_READBACK.json'
INDEX=ROOT/'stage/docs/RESEARCH_STATUS.md'
def links(f):
    targets=re.findall(r'\]\(([^)]+)\)',f.read_text())
    for path in targets:
        if path.startswith('https://'):continue
        q=(f.parent/path).resolve()
        assert q.is_relative_to(ROOT) and q.is_file() and q.stat().st_size>0,q
    return len(targets)
def reconcile():
    a,rows,info,g,led,total,C,perf,p,b,pos=dataset()
    assert not FINAL.exists() and not list(OUT.rglob('FAIL*'))
    assert _sha(H/'PREDICTIONS.json')==info['prediction_sha'] and _sha(REG)=='acb77ccbb4e55dcce39bbd9c2591bfbdcc0e173802722d7c23d05d689237b9fb'
    n=0
    for f in list(OUT.rglob('START.json')):
        v=read(f)
        assert _retired(v['pid'],v['ticks']) and v['auth']==_sha(AUTH) and read(f.parent/'END.json')['state']=='PASS'
        n+=1
    assert n==20
    assert a['ledger']==_ledger(OUT/'read',read(OUT/'read/SAMPLING.json'))
    s.leases.verify_inputs(info)
    historical=sorted((r for i in range(16) for r in read(PRE/'cold'/f'slot{i}/RESULT.json')),key=lambda r:r['id'])
    assert len(historical)==960
    for i,k in enumerate('CDEFG'):
        part=historical[192*i:192*(i+1)]
        for j,model in enumerate(MODELS):
            cm=[0]*8
            for r,sc in zip(part,g['panels'][k]['scores'],strict=True):
                is_pos=not any(r['safe']);alert=sc[j]<.05
                cm[2*int(not is_pos)+int(not alert)]+=1
                if r['rear'][0]:cm[5]+=1;cm[4]+=int(alert)
                if r['safe']==[False,True,False]:cm[7]+=1;cm[6]+=int(alert)
            assert g['panels'][k]['metrics'][model]==cm
    scores=read(H/'PREDICTIONS.json')['scores']
    for j,model in enumerate(MODELS):
        groups=[[],[],[],[]]
        for r,sc in zip(rows,scores,strict=True):
            choices=r['arms'][:3];ok=any(v['outcome']=='arrival' and min(v['gap'])>=.05 for v in choices)
            groups[2*int(ok)+int(sc[j]>=.05)].append(r['id'])
        vv=perf['all'][model]
        assert vv['cm']==list(map(len,groups)) and vv['fn']==groups[1] and vv['fp']==groups[2]
    for k,v in a['paired'].items():
        counts=[[],[],[],[],[],[]]
        for r in rows:
            def get(name):
                j=NAMES.index(name)
                if j>=4 and r['side']==1:j^=1
                return r['arms'][j]
            x,y=get(v['base']),get(v['target'])
            flags=[x['contact']==1 and y['contact']!=1,x['contact']!=1 and y['contact']==1,x['contact']!=0 and y['contact']==0,
                   not x['clear'] and y['clear'],x['clear'] and not y['clear'],x['contact']==1 and y['clear']]
            for arr,flag in zip(counts,flags):
                if flag:arr.append(r['id'])
        assert counts==[v[k] for k in ('rear_rescued','rear_added','new_front','safe_gain','safe_loss','saved_to_clear')]
    guard()
    scripts=sorted(E.glob('t102[67]_*.py'))+sorted(E.glob('t102[67]_*.sh'))
    docs=sorted(D.glob('T102[67]_*'))
    link_counts={base.pin(f):links(f) for f in docs if f.suffix=='.md'}
    assert FIG.read_bytes()[:8]==b'\x89PNG\r\n\x1a\n'
    for p in [PRE,H]:
        assert _sha(p/'LOCAL_READBACK.json')==info['previous'][p.name]['receipt']['sha256']
    sizes={p.name:sum(f.stat().st_size for f in p.rglob('*') if f.is_file()) for p in [PRE,H,OUT]}
    sizes['scripts_docs']=sum(f.stat().st_size for f in scripts+docs)
    assert sizes[PRE.name]<24*2**20 and sizes[H.name]<960*2**20 and sizes[OUT.name]+sizes['scripts_docs']<39*2**20
    assert sum(sizes.values())+2**20<2**30
    write(OUT/'EXIT_AND_HASH.json',dict(state='PASS',bytes_before_close=sizes,bytes_max=2**30,checked_links=link_counts,
        matched_historical=960,matched_new=80,paired_comparisons=len(a['paired']),audit_processes=n,other_processes=77,services=2,
        prediction_exited=True,ledger=led,preregistered_weights=_sha(PRE/'FROZEN.json'),remote=False,
        pre_index_sha256=_sha(INDEX),synthetic_note='A draft test counted distinct offsets instead of (time, offset). Fixed before audit. No measured run changed.'))
    files=[*scripts,*docs,PRE/'LOCAL_READBACK.json',H/'LOCAL_READBACK.json',*sorted(f for f in OUT.rglob('*') if f.is_file())]
    t.receipt(files,FINAL)
    print('LOCAL_SHA256_READBACK_PASS',len(files),_sha(FINAL),sizes,led,link_counts,flush=True)
def index():
    a,rows,info,g,led,total,C,perf,p,b,pos=dataset()
    t.check_receipt(FINAL)
    assert read(OUT/'EXIT_AND_HASH.json')['pre_index_sha256']==_sha(INDEX)
    assert _sha(H/'LOCAL_READBACK.json')==info['previous'][H.name]['receipt']['sha256']
    old=INDEX.read_bytes();stamp=datetime.datetime.now().strftime('%Y-%m-%d %H:%M')
    assert b'T1027_EARLY_RESULTS.md' not in old
    nav='day_20261206/global_static_fixed_panel';run='../runs/t817_direction_control'
    k=a['panels']['all'];names=['original','late_small','late_large','early','steer_same','steer_opposite','joint_same','joint_opposite']
    summary='、'.join(str(k[j]['rear']) for j in names);safe='、'.join(str(k[j]['safe']) for j in names)
    text=f"""{stamp} **T1026–T1027 独审完成。提前预警{yn(a['warning_pass'])}，相对直接回归优势{yn(a['superior'])}，干预协同{yn(a['synergy_pass'])}。** [结果与配对表]({nav}/{DOC.name}) · [图]({nav}/{FIG.name}) · [论文补证]({nav}/{PAPER.name}) · [事前协议]({nav}/T1026_EARLY_PROTOCOL.md) · [冻结预测]({run}/t1027_intervention/PREDICTIONS.json) · [独立复核]({run}/t1027_evidence/check/RESULT.json) · [收据]({run}/t1027_evidence/LOCAL_READBACK.json)。

历史 C–G 共 960 起点，0.8 秒五包输入，1.0 秒三臂均不安全为阳性。H 独立 80 布局，常规及后人近快压力各 40。分人检出 {p['cm'][0]}/{pos}、误报 {p['cm'][2]}/{80-pos}，直接检出 {b['cm'][0]}/{pos}、误报 {b['cm'][2]}/{80-pos}，原控制后碰报警 {len(p['rear_hits'])}/{len(C['original_rear'])}。640 条、{total['steps']:,} 物理步，超时 {total['timeout']}、越界 {total['boundary']}、缺测 0。原、晚减、晚增、早增、同号转、异号转、同号联合、异号联合依次后碰 {summary}，安全到达 {safe}。三臂失守后至少一项提前干预达标 {len(C['any_early_clear'])}/{pos}，原后碰中至少一项提前达标 {len(C['rear_some_early_clear'])}/{len(C['original_rear'])}。这是事后覆盖上界。真实 Actor 与优化器更新均为 0，未证明训练后闭环收益。未加相机、全场、外验、晋升、推送或投稿，三区稿保留。

16 名工人，Stage 暂停及恢复各 {led['pauses']} 次，Phase 仅读资源元数据。GPU 历史 QR 与新批重抽核验分别为 {g['gpu']['enabled']} 和 {a['gpu']['enabled']}。两个服务、预测进程、登记阶段与独审工人已退出。核对 {info['inputs_checked']:,} 个去重输入。独审草稿合成检查曾漏计时点，使用时点与幅度联合判重后通过，物理原件不变。远端未核。本地收据 SHA-256 为 {_sha(FINAL)}。

"""
    for link in re.findall(r'\]\(([^)]+)\)',text):assert (INDEX.parent/link).is_file()
    tmp=INDEX.with_name('.T1027_status.new')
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
        if sys.argv[1]=='seal':reconcile()
        else:index()
