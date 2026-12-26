"""Read-only reconciliation of both completed runs, followed by one receipt and index entry."""
import os,re,fcntl,datetime,shutil,time
import numpy as np
from t1031_report import (s,R,D,H,OUT,PRE,ROOT,REG,E,AUTH,read,write,t,fixed,guard,base,ARMS,_sha,_retired,
                         FIG,FIG2,DOC,NOTE,packets,ok,ids,NAMES,pairrow,generate,LAB,ci,seq,num)
from t1031_recount import check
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
    assert _sha(REG)=='cb71ec659c7b4d18650009c8b1c8e936049db11fb913b7ac38fd06a7bebc7ff2'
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
    assert a['totals']['steps']+a['auxiliary']<=5644800
    phases=['train_read/END.json','FROZEN.json','fit/END.json','test_read/START.json','test_read/END.json','FORECAST.json','forecast/END.json','read/START.json','read/END.json','check/START.json']
    times=[(OUT/f).stat().st_mtime_ns for f in phases]
    assert times==sorted(times) and times[1]<times[3] and times[5]<times[7]
    pred=read(OUT/'FORECAST.json')
    assert pred['frozen']==fit['frozen']==_sha(OUT/'FROZEN.json')
    assert pred['test_sha']==_sha(OUT/'test_read/RESULT.json') and _sha(OUT/'FORECAST.json')==s.end('forecast')['sha']
    assert read(OUT/'FROZEN.json')['train_sha']==_sha(OUT/'train_read/RESULT.json')
    assert a['independent']==check(a,rows,pred['predictions'])
    for task,ref in a['risk'].items():
        assert len(ref['valid'])+len(ref['missing'])==48
        for k,x in ref['metrics'].items():
            assert len(x['correct'])+len(x['opposite'])+len(x['tie'])+len(x['true_tie'])==48
            assert len(x['kept'])+len(x['false_both'])==len(x['pred_both'])
            assert all(i>=48 for i in x['true_tie']+x['correct']+x['opposite']+x['tie'])
    masks=dict(all=rows,original_rear=[r for r in rows if r['arms'][0]['contact']==1],
               stress=[r for r in rows if r['layout']=='stress'],K=rows[48:],
               original_clear=[r for r in rows if r['arms'][0]['clear']])
    def quant(x,y):
        if not x:assert y is None
        else:np.testing.assert_allclose(np.percentile(x,[10,50,90],axis=0),y,rtol=0,atol=1e-9)
    for name,vals in a['timing'].items():
        for j,v in enumerate(vals):
            take=[r['arms'][j] for r in masks[name]]
            for k in (0,1):
                quant([x['threshold'][k]/500 for x in take if x['threshold'][k] is not None],v['first_s'][k])
                quant([x['steps']/500 for x in take if x['contact']==k],v[['front_s','rear_s'][k]])
                assert v['short_before_36'][k]==sum(x['threshold'][k] is not None and x['threshold'][k]<=1800 for x in take)
            for field,key in [('gap','min_mm'),('upper','upper_mm')]:quant([[u*1000 for u in x[field]] for x in take],v[key])
    for name,pairs in a['response'].items():
        for pair,v in pairs.items():
            i,j=map(int,pair.split('_'))
            pairs0=[(r['arms'][i],r['arms'][j]) for r in masks[name]]
            quant([y['xy'][2][0]-x['xy'][2][0] for x,y in pairs0],v['disp_28_mm'])
            quant([[1000*(y['gap'][k]-x['gap'][k]) for k in [0,1]] for x,y in pairs0],v['changes_mm'])
            for k,d in enumerate(v['dv']):quant([y['velocity'][k]-x['velocity'][k] for x,y in pairs0 if x['velocity'][k]!=None and y['velocity'][k]!=None],d)
    # These checks only verify the reported descriptive observations. They never refit a readout.
    assert [a['paired'][k]['loss'] for k in ('1_2','0_2','3_2')]==[[50],[49],[25]]
    assert sum(a['conditions'].values())==7 and not a['conditions']['no_clear_loss']
    assert len(a['paired']['1_2']['gain'])-len(a['paired']['1_2']['loss'])==20
    con=a['response']['original_rear']['1_2']
    assert [round(x,2) for x in [con['disp_28_mm'][1],*con['changes_mm'][1]]]==[11.63,-10.77,11.29]
    for k,x,vals in [(50,0,[(1,58.61),(2,45.54)]),(49,0,[(0,54.34),(1,48.15),(2,44.79)]),(25,1,[(3,52.74),(2,49.70)])]:
        for j,value in vals:
            v=rows[k]['arms'][j]
            assert round(1000*min(v['gap']),2)==round(1000*v['gap'][x],2)==round(1000*min(v['upper']),2)==value
    assert rows[25]['arms'][2]['threshold'][1]==1881 and rows[25]['split']=='J'
    v=a['timing']['original_rear'][2]
    assert len(v['limited_rear'])==13 and [i for i in v['limited_rear'] if rows[i]['arms'][2]['threshold'][1]>=1800]==[25]
    assert len(a['timing']['all'][2]['limited_front'])==len(a['timing']['all'][2]['limited_rear'])==13
    assert a['tables']['original_rear']['safe'][1:3]==[7,27]
    for side in [0,1]:
        u=np.array([r['arms'][1]['seed_action'] for r in rows[side::2]])
        assert (u[:,1]>0).all() and list(np.round(np.median(u,0),4))==[[.7545,.0961],[.7639,.0510]][side]
    assert a['tables']['positive']['front'][-2:]==[36,43] and a['tables']['negative']['front'][-2:]==[0,0]
    assert round(float(np.max(a['mechanics']['max_mm'])),3)==.978 and not a['mechanics']['symmetric']
    for j in [4,5]:
        for label,expected in [('auto',[81.45,83.99]),('rep',[81.65,84.72])]:
            def change(r,arm):
                if label=='rep':return r['clone']['xy'][arm][2][0]-r['clone']['xy'][3][2][0]
                return r['arms'][arm]['xy'][2][0]-r['arms'][1]['xy'][2][0]
            delta=[change(rows[i],j)-change(rows[i+1],9-j) for i in range(0,96,2)]
            assert round(float(np.median(delta)),2)==expected[j-4]
    for task,idx,j,truth,guess,gains in [('early',82,1,-2.43,3.81,12),('late',93,3,-.70,.70,26)]:
        z=a['risk'][task]['metrics']
        assert z['split']['opposite']==[idx] and len(z['constant']['gain']['right'])==z['split']['gain']['n']==gains
        assert len(z['split']['loss']['right'])==z['split']['loss']['n']==int(task=='early')
        y=pred['predictions'][idx-48][task]['split']
        assert round(1000*(y[1]-y[0]),2)==guess
        r=rows[idx]['arms']
        assert round(1000*(min(r[2]['gap'])-min(r[j]['gap'])),2)==truth
    assert a['risk']['early']['missing']==[53] and a['risk']['early']['metrics']['split']['tie']==[53]
    assert max(pred['predictions'][2]['early']['split'])<.05
    tie=a['risk']['late']['metrics']['split']['true_tie']
    assert len(tie)==7 and tie==a['risk']['late']['metrics']['split']['false_move']
    for k in tie:
        u,v=rows[k]['arms'][2:4]
        assert min(u['gap'])==min(v['gap'])==u['pre'][1]==v['pre'][1]
    for path,doc in zip((DOC,NOTE),generate()):
        assert doc==path.read_text() and '__' not in doc and 'nan' not in doc.lower().split()
        count=0
        for line in doc.splitlines():
            if line.startswith('|'):
                if not count:count=line.count('|')
                assert count==line.count('|'),line
            else:count=0
    cn=DOC.read_text();en=NOTE.read_text()
    assert all(pairrow(v) in cn for v in a['paired'].values())
    for j,k in enumerate(ARMS):
        v=a['by_arm'][k]
        assert f"|{LAB[j]} {NAMES[j]}|{v['arrival']}|{v['clear']}|{v['arrival']-v['clear']}|{v['front']}|{v['rear']}|{v['timeout']}|{v['boundary']}|0|{v['steps']:,}|" in cn
        u=a['tables']['original_rear']
        assert f"|{LAB[j]}|{v['arrival']}|{v['clear']}|{v['arrival']-v['clear']}|{v['front']}|{v['rear']}|{v['timeout']}|{v['boundary']}|{u['safe'][j]}|{u['front'][j]}|" in en
    for r in masks['original_rear']:assert f"|L{r['i']:02d}|" in cn
    for f in (FIG,FIG2):
        b=f.read_bytes()
        assert b[:8]==bytes.fromhex('89504e470d0a1a0a') and b[-8:-4]==b'IEND' and len(b)>40000
    scripts=sorted(E.glob('t103[01]_*.py'))+sorted(E.glob('t103[01]_*.sh'))
    docs=sorted(D.glob('T103[01]_*'))
    link_counts={base.pin(f):links(f) for f in docs if f.suffix=='.md'}
    sizes={p.name:sum(f.stat().st_size for f in p.rglob('*') if f.is_file()) for p in [H,OUT]}
    sizes['scripts_docs']=sum(f.stat().st_size for f in scripts+docs)
    assert sizes[H.name]<940*2**20 and sizes[OUT.name]+sizes['scripts_docs']+2**20<84*2**20
    assert sum(sizes.values())+2**20<2**30 and shutil.disk_usage(R).free>40*2**30
    write(OUT/'EXIT_AND_HASH.json',dict(state='PASS',bytes_before_close=sizes,bytes_max=2**30,checked_links=link_counts,
        physical_processes=58,audit_processes=56,retired_service_pid=reg['service_pid'],retired_service_ticks=reg['service_ticks'],
        ledger=env,remote=False,pre_index_sha256=_sha(INDEX),timing_order=dict(zip(phases,times)),physical_inputs=len(reg['inputs']),
        unique_inputs=len(set(reg['inputs'])|set(info['inputs'])),trials=576,cloned_windows=576,independent=a['independent']))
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
    assert b'T1031_TIMING_RESULTS.md' not in old
    nav='day_20261206/global_static_fixed_panel';run='../runs/t817_direction_control'
    p=a['paired']['1_2'];m=a['mechanics'];u=a['tables']['original_rear'];z=a['tables']['all'];T=a['totals'];w=a['risk']
    def series(k):return '、'.join(map(str,z[k]))
    def verdict(k):
        v=w[k];q=v['metrics']['split']
        return f"{ok(v['passed'])}，有效 {len(v['valid'])}/48，新增判对 {len(q['gain']['right'])}/{q['gain']['n']}，损失判对 {len(q['loss']['right'])}/{q['loss']['n']}，分人 / 直接 MAE {num(q['mae'])} / {num(v['metrics']['direct']['mae'])} 毫米"
    text=f"""{stamp} **T1030–T1031 完成独审。提前三拍的联合条件{ok(a['physical_pass'])}。** [配对表和逐例结果]({nav}/{DOC.name}) · [结局图]({nav}/{FIG.name}) · [镜像和读出图]({nav}/{FIG2.name}) · [英文补证]({nav}/{NOTE.name}) · [协议]({nav}/T1030_MIRROR_PROTOCOL.md) · [留出预测]({run}/t1031_evidence/FORECAST.json) · [复核]({run}/t1031_evidence/check/RESULT.json) · [退出和核对]({run}/t1031_evidence/EXIT_AND_HASH.json) · [收据]({run}/t1031_evidence/LOCAL_READBACK.json)。

J、K 各 24 个独立布局，各含两个镜像起点。576 条正式轨迹 {T['steps']:,} 步、576 个短窗 {a['auxiliary']:,} 步，超时 {T['timeout']}、越界 {T['boundary']}、缺测 0。原控制、0.8 秒开始先增后减、0.2 秒开始先增后减、提前增驱取消后段减驱、原两阶段加负转及正转，依次安全到达 {series('safe')}，后碰 {series('rear')}，前碰 {series('front')}。B → A 新增达标 {len(p['gain'])} 个、损失 {len(p['loss'])} 个，净增 95% 区间 {ci(p['safe_ci'])} 个百分点。原后碰 {u['n']} 个中 A 达标 {u['safe'][2]} 个、到达不足 {u['short'][2]} 个、前碰 {u['front'][2]} 个、后碰 {u['rear'][2]} 个。通用命令镜像{ok(m['symmetric'])}，B 回放最大误差 {m['replay_error']:.3g}。

K 离线早期预测{verdict('early')}。晚期预测{verdict('late')}。零例分母不能判定准确率。真实 Actor 和优化器更新均为 0，预测未介入控制，未证明训练后闭环收益。未加相机、全场、外验、晋升、推送或投稿。原三区稿保留。

Stage 16 工人，暂停及恢复各 {env['pauses']} 次，Phase 只读资源元数据。独立 QR 使用{'空闲 GPU' if fit['gpu']['enabled'] else 'CPU'}，重抽核验使用{'空闲 GPU' if a['gpu']['enabled'] else 'CPU'}。服务和 114 个登记阶段与工人均已核退出。去重输入 {receipt['unique_inputs']:,} 个。本地收据 SHA-256 为 {_sha(FINAL)}。远端未核。

"""
    for link in re.findall(r'\]\(([^)]+)\)',text):assert (INDEX.parent/link).is_file()
    tmp=INDEX.with_name('.T1031_status.new')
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
        if sys.argv[1]=='seal':verify()
        else:index()
