"""Close after independent reproduction. No simulator, fit or additional trial."""
import os,re,fcntl,datetime,shutil,hashlib
import numpy as np
from t1029_paper import (s,R,D,H,OUT,PRE,ROOT,REG,E,AUTH,read,write,t,fixed,guard,base,ARMS,_sha,_retired,
    FIG,DOC,NOTE,packets,ok,ids,TITLES,pairrow)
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
def code(x):
    if x['outcome']=='collision':return 0 if x['contact']==1 else 1
    if x['outcome']!='arrival':return 4
    return 3 if min(x['gap'])>=.05 else 2
def tables(a,rows):
    raw=np.array([[code(x) for x in r['arms']] for r in rows])
    assert raw.shape==(64,8)
    sc=np.array([r['side'] for r in rows])
    m=np.asarray([all(abs(v)<=1.e-4 for v in r['dx']) and all(u[2] for u in r['cal']) for r in rows])
    assert np.flatnonzero(m).tolist()==a['matching']['ok']
    assert np.flatnonzero(~m).tolist()==a['matching']['failed']
    assert a['matching']['coverage']==bool(sum(m)>=.90*64)
    assert a['cases']['rear']==np.flatnonzero(raw[:,0]==0).tolist()
    assert a['cases']['rear_to_front']==np.flatnonzero((raw[:,0]==0)&(raw[:,5]==1)).tolist()
    assert a['cases']['rear_to_clear']==np.flatnonzero((raw[:,0]==0)&(raw[:,5]==3)).tolist()
    assert a['cases']['rear_any_clear']==np.flatnonzero((raw[:,0]==0)&(raw[:,4:]==3).any(1)).tolist()
    assert a['cases']['all_eight_fail']==np.flatnonzero((raw!=3).all(1)).tolist()
    assert a['cases']['before_switch']==[r['id'] for r in rows if r['arms'][4]['steps']<=1800]
    assert a['cases']['seq_reached']==[r['id'] for r in rows if r['arms'][4]['steps']>1800]
    for cohort,data in a['detail'].items():
        for j,v in enumerate(data):
            pool=[r for r in rows if cohort=='all' or (cohort=='base_rear' and code(r['arms'][0])==0) or (cohort=='stress' and r['layout']=='stress')]
            grp=[r for r in pool if code(r['arms'][j])==2]
            assert v['under']==[r['id'] for r in grp]
            for name,i in [('front',0),('rear',1)]:
                assert v['limited_'+name]==[r['id'] for r in grp if r['arms'][j]['gap'][i]<r['arms'][j]['gap'][1-i]]
                if pool:assert abs(np.median([r['arms'][j]['gap'][i] for r in pool])*1000-v[name+'_margin_mm'][1])<1e-9
            for k,b in enumerate(v['vx_mps']):
                series=[r['arms'][j]['speed04'][k] for r in pool if r['arms'][j]['speed04'][k] is not None]
                if series:assert abs(np.median(series)-b[1])<1.e-10
            if grp:
                d=[1000*min(r['arms'][j]['gap']) for r in grp]
                assert abs(np.median(d)-v['gap_min_mm'][1])<1.e-9 and abs(max(d)-v['gap_min_max_mm'])<1.e-9
    for label,v in a['timing'].items():
        pool=[r for r in rows if dict(all=True,base_rear=code(r['arms'][0])==0,sustained_front=code(r['arms'][4])==1,
            switched_to_front=code(r['arms'][0])==0 and code(r['arms'][5])==1,base_safe=code(r['arms'][0])==3)[label]]
        assert v['n']==len(pool)
        for j,label2 in enumerate(['early_front','early_rear']):
            assert v[label2]==[r['id'] for r in pool if (r['arms'][5]['first_below'][j] or 10**7)<=1800 or r['arms'][5]['first_below'][j]==0]
        assert v['early_either']==sorted(set(v['early_front']+v['early_rear']))
        assert v['still_eligible']==[r['id'] for r in pool if r['id'] not in v['early_either'] and r['arms'][5]['steps']>1800]
    for name,n in [('ordinary',32),('transition',16),('stress',16)]:
        for side in (1,-1):
            for policy in ['85188','379cf']:
                assert sum(r['layout']==name and r['side']==side and r['policy']==policy for r in rows)==n//4
    for key,v in a['tables'].items():
        selected=[r['id'] for r in rows if dict(all=True,matched=r['matched'],missed=not r['matched'],base_rear=code(r['arms'][0])==0,
            base_safe=code(r['arms'][0])==3,ordinary=r['layout']=='ordinary',transition=r['layout']=='transition',stress=r['layout']=='stress',
            original_actor=r['policy']=='85188',alternate_actor=r['policy']=='379cf',before_switch=r['arms'][4]['steps']<=1800,after_switch=r['arms'][4]['steps']>1800)[key]]
        assert len(selected)==v['n']
        for mirror,z in [(False,v),(True,a['mirror'][key])]:
            for j in range(8):
                r0=[raw[k,j^1 if mirror and sc[k]==1 and j in [2,3,6,7] else j] for k in selected]
                assert [r0.count(n) for n in range(5)]==[z[t0][j] for t0 in ('rear','front','insufficient','safe','other')]
                assert r0.count(2)+r0.count(3)==z['arrival'][j]
        if key in a['cross']:
            for k,mat in a['cross'][key].items():
                i,j=map(int,k.split('_'));counts=[[0]*5 for _ in range(5)]
                for z in selected:counts[raw[z,i]][raw[z,j]]+=1
                assert counts==mat
        if key in a['temporal']:
            for j,b in enumerate(a['temporal'][key]):
                for c,t0 in enumerate(['rear','front']):
                    steps=[rows[k]['arms'][j]['steps'] for k in selected if raw[k,j]==c]
                    assert len(steps)==b[t0]['n'] and sum(v<=1800 for v in steps)==b[t0]['by_3_6']
                    assert sum(v>3000 for v in steps)==b[t0]['after_6']
                    if steps:assert abs(np.median(steps)*.002-b[t0]['time_s'][1])<1.e-12
    rng=np.random.default_rng(1029)
    idx=np.concatenate([rng.choice([r['id'] for r in rows if r['layout']==k],(10000,z)) for k,z in [('ordinary',32),('transition',16),('stress',16)]],1)
    for use,group in enumerate([a['paired'],a['subset']]):
        allowed=m if use else np.ones(64,dtype=bool)
        for key,v in group.items():
            guard()
            i,j=map(int,key.split('_'));assert v['n']==sum(allowed)
            x,y=raw[:,i],raw[:,j]
            for name,condition in [('rear_removed',(x==0)&(y!=0)),('rear_added',(x!=0)&(y==0)),('front_removed',(x==1)&(y!=1)),
                    ('front_added',(x!=1)&(y==1)),('switch_to_front',(x==0)&(y==1)),('gain',(x!=3)&(y==3)),('loss',(x==3)&(y!=3)),('rear_to_safe',(x==0)&(y==3))]:
                assert v[name]==np.flatnonzero(allowed&condition).tolist()
            for name,outcome,sign in [('rear_ci',0,1),('front_ci',1,1),('safe_ci',3,-1)]:
                delta=((x==outcome).astype(int)-(y==outcome).astype(int))*sign*allowed
                den=allowed[idx].sum(1);num=delta[idx].sum(1)
                if np.any(den):
                    np.testing.assert_allclose(np.percentile(num[den>0]/den[den>0],[2.5,97.5]),v[name],rtol=0,atol=1.e-14)
                else:assert v[name]==[None,None]
            enough=np.sum(allowed&(x==0))>=6
            common=enough and min(v['rear_ci'])>0 and not v['front_added'] and not v['loss']
            assert bool(common and (not use or sum(m)>=.9*64))==v['direction_gate']
            assert bool(common and min(v['safe_ci'])>0 and v['rear_to_safe'] and v['delta_timeouts']<=0 and v['delta_boundary']<=0)==v['strict']
    assert a['main_pass']==a['paired']['0_5']['strict']
    for k,values in a['times'].items():
        i,j=map(int,k.split('_'))
        for ti,v in enumerate(values,2):
            z=[1000*(b[j]['xy'][ti][0]-b[i]['xy'][ti][0]) for b in (r['arms'] for r in rows) if b[i]['xy'][ti] and b[j]['xy'][ti]]
            assert len(z)==v['n']
            if z:assert abs(np.median(z)-v['delta_mm'][1])<1.e-10
    for name,off in [('minus',1),('plus',4)]:
        for shift,key in enumerate(['front','diff','both','interaction']):
            def delta(w):
                arr=np.array(w)
                return arr[off+shift]-arr[0] if shift<3 else arr[off+2]+arr[0]-arr[off]-arr[off+1]
            z=np.stack([delta(r['windows']) for r in rows])
            np.testing.assert_allclose(np.percentile(z,[10,50,90],axis=0),a['mechanical'][name][key]['quantiles'],rtol=0,atol=1.e-10)
    return raw

def reconcile():
    a,rows,info,hist,env=packets()
    assert not FINAL.exists() and not list(OUT.rglob('FAIL*')) and not (OUT/'STOP').exists()
    assert _sha(REG)=='65c2af045d3dc33058bb2b94def6ea6dbe24ed9c8eb7e9374844582644746095'
    assert _sha(D/'T1028_COUPLING_AUTHORIZATION.json')=='e0804a67ab16a1dec21542e777214079f3cc905ccdc02a15f744bb9231e7435e'
    n=0
    for p,doc,expected in [(OUT,AUTH,20),(PRE,D/'T1028_COUPLING_AUTHORIZATION.json',37),(H,REG,58)]:
        guard();procs=list(p.rglob('START.json'));assert len(procs)==expected
        if p!=OUT:
            j=read(doc);assert _retired(j['service_pid'],j['service_ticks'])
            assert _sha(p/'LOCAL_READBACK.json')==info['previous'][p.name]['receipt']['sha256']
        for f in procs:
            b=read(f)
            assert _retired(b['pid'],b['ticks']) and b['auth']==_sha(doc) and read(f.parent/'END.json')['state']=='PASS'
            n+=1
    assert a['ledger']==_ledger(OUT/'read',read(OUT/'read/SAMPLING.json'))
    assert a['totals']['steps']+a['auxiliary']<=4505600 and a['totals']['n']==512
    assert info['fit']==info['actor_updates']==info['physics']==a['actor_updates']==a['missing']==0
    s.leases.verify_inputs(info)
    raw=tables(a,rows);guard()
    drift=read(OUT/'SIDE_AND_MARGIN.json')
    for path,sha in drift['inputs'].items():assert _sha(ROOT/path)==sha
    assert len(drift['rows'])==64 and not drift['ambiguous_return']
    for side in (1,-1):
        subset=[r for r in rows if r['side']==side]
        group=drift['side_stats'][str(side)]
        for j,v in enumerate(group['counts']):
            assert v['clear']==sum(code(r['arms'][j])==3 for r in subset) and v['front']==sum(code(r['arms'][j])==1 for r in subset)
        assert group['counts'][2]['front']==group['counts'][3]['front']==(32 if side==1 else 0)
        for key,v in group['pairs'].items():
            i,j=map(int,key.split('_'));q=v['quantiles'][1]
            for col,(k,axis) in enumerate([(0,0),(1,0),(2,0),(2,1)]):
                values=[(r['arms'][j]['xy'][k][axis]-r['arms'][i]['xy'][k][axis])*1000 for r in subset]
                assert abs(np.median(values)-q[col])<1.e-9
            assert abs(q[4])<.01
            if side==1:assert q[4]<0 and q[5]>0
            if i==1:assert abs(q[2]-(65 if side==1 else 3))<.5
    assert len(a['detail']['all'][5]['limited_front'])==7 and len(a['detail']['all'][5]['limited_rear'])==13
    for j,x in [(6,5),(7,4)]:
        assert a['tables']['base_rear']['safe'][j]==x and a['tables']['base_rear']['front'][j]==4 and len(a['paired'][f'5_{j}']['loss'])==26
    assert [r['id'] for r in rows if r['arms'][5]['clear'] and not any(v['clear'] for v in r['arms'][6:])]==a['cases']['paired_neither']
    assert read(H/'audit/RESULT.json')['geometry_rechecked']>0
    cn=DOC.read_text();en=NOTE.read_text()
    for doc in (cn,en):
        count=0
        for line in doc.splitlines():
            if line.startswith('|'):
                if not count:count=line.count('|')
                assert line.count('|')==count,line
            else:count=0
    assert '__INTERPRET__' not in cn and 'T1029_MATCHED_RESULTS.md' in en
    assert all(pairrow(k,v) in cn for k,v in a['paired'].items())
    for j,k in enumerate(ARMS):
        v=a['by_arm'][k]
        assert f"|{TITLES[j]}|{v['arrival']}|{v['clear']}|{v['arrival']-v['clear']}|{v['front']}|{v['rear']}|{v['timeout']}|{v['boundary']}|0|{v['steps']:,}|" in cn
        vals=[list(raw[:,j]).count(i) for i in range(5)];u=raw[raw[:,0]==0,j].tolist()
        assert '|'+'|'.join(map(str,[vals[3],vals[2],vals[1],vals[0],vals[4],u.count(1),u.count(3)]))+'|' in en
    for i in np.flatnonzero(raw[:,0]==0):assert '|I'+str(i)+'|'+'|'.join('后前欠达余'[j] for j in raw[i])+'|' in cn
    scripts=sorted(E.glob('t102[89]_*.py'))+sorted(E.glob('t102[89]_*.sh'))
    docs=sorted(D.glob('T102[89]_*'))
    link_counts={base.pin(f):links(f) for f in docs if f.suffix=='.md'}
    assert (D/'T1029_TIMING_AND_DRIFT.png').read_bytes()[:8]==bytes.fromhex('89504e470d0a1a0a')
    assert FIG.read_bytes()[:8]==b'\x89PNG\r\n\x1a\n'
    sizes={p.name:sum(f.stat().st_size for f in p.rglob('*') if f.is_file()) for p in [PRE,H,OUT]}
    sizes['scripts_docs']=sum(f.stat().st_size for f in scripts+docs)
    assert sizes[PRE.name]<24*2**20 and sizes[H.name]<940*2**20 and sizes[OUT.name]+sizes['scripts_docs']+2**20<60*2**20
    assert sum(sizes.values())+2**20<2**30 and shutil.disk_usage(R).free>40*2**30
    write(OUT/'EXIT_AND_HASH.json',dict(state='PASS',bytes_before_close=sizes,bytes_max=2**30,checked_links=link_counts,
        matched_historical=80,matched_new=64,paired_comparisons=len(a['paired']),matched_subset_comparisons=len(a['subset']),
        audit_processes=20,other_processes=n-20,services=2,ledger=env,remote=False,pre_index_sha256=_sha(INDEX),
        trials=512,cloned_windows=2048,independent_interval_recount=True))
    files=[*scripts,*docs,PRE/'LOCAL_READBACK.json',H/'LOCAL_READBACK.json',*sorted(f for f in OUT.rglob('*') if f.is_file())]
    t.receipt(files,FINAL)
    print('LOCAL_SHA256_READBACK_PASS',len(files),_sha(FINAL),sizes,env,link_counts,flush=True)
def index():
    a,rows,info,hist,env=packets()
    for p in [PRE,H,OUT]:
        guard();t.check_receipt(p/'LOCAL_READBACK.json')
    assert read(OUT/'EXIT_AND_HASH.json')['pre_index_sha256']==_sha(INDEX)
    old=INDEX.read_bytes();stamp=datetime.datetime.now().strftime('%Y-%m-%d %H:%M')
    assert b'T1029_MATCHED_RESULTS.md' not in old
    nav='day_20261206/global_static_fixed_panel';run='../runs/t817_direction_control'
    p=a['paired']['0_5'];m=a['matching'];u=a['tables']['base_rear'];z=a['tables']['all'];T=a['totals']
    def series(k):return '、'.join(map(str,z[k]))
    text=f"""{stamp} **T1028–T1029 独审完成。双向等纵移 {len(m['ok'])}/64，先增后减联合门槛{ok(a['main_pass'])}。** [中文报告与逐例结果]({nav}/{DOC.name}) · [图]({nav}/{FIG.name}) · [时点与分侧图]({nav}/T1029_TIMING_AND_DRIFT.png) · [英文补证]({nav}/{NOTE.name}) · [机械协议]({nav}/T1028_COUPLING_PROTOCOL.md) · [事前设计]({nav}/T1029_MATCHED_PROTOCOL.md) · [独立复核]({run}/t1029_evidence/check/RESULT.json) · [退出与核对]({run}/t1029_evidence/EXIT_AND_HASH.json) · [收据]({run}/t1029_evidence/LOCAL_READBACK.json)。

H 组 80 布局 480 条为历史机制诊断。新 I 组按常规、过渡、后人压力分成 32、16、16 布局。512 条正式轨迹 {T['steps']:,} 步、2048 个机械短窗 {a['auxiliary']:,} 步，超时 {T['timeout']}、越界 {T['boundary']}、缺测 0。首拍双向配平最大端点绝对误差 {max(m['err_max']):.4f} mm。原控制、单拍增驱、等纵移负转及正转、持续增驱、先增后减、先增后减叠负转及正转，依次后碰 {series('rear')}，前碰 {series('front')}，安全到达 {series('safe')}。主方案下，原后碰 {u['n']} 例中后碰 {u['rear'][5]}、前碰 {u['front'][5]}、到达未达净空 {u['insufficient'][5]}、安全到达 {u['safe'][5]}。全组新增安全到达 {len(p['gain'])}，损失 {len(p['loss'])}，新增前碰 {len(p['front_added'])}。13 个原后碰起点均在 3.6 秒开始减驱前跌破后人净空线。真实 Actor 与优化器更新均为 0。未证明已学策略的闭环收益，未加相机、全场、外验、晋升、推送或投稿，三区稿保留。

Stage 16 工人，按内存余量分批，暂停及恢复各 {env['pauses']} 次，Phase 只读资源元数据。GPU 历史复核和新批重抽核验分别为 {hist['gpu']['enabled']}、{a['gpu']['enabled']}。两服务和 115 个登记阶段与工人已核退出。去重输入 {info['inputs_checked']:,} 个。本地收据 SHA-256 为 {_sha(FINAL)}。远端未核。

"""
    for link in re.findall(r'\]\(([^)]+)\)',text):assert (INDEX.parent/link).is_file()
    tmp=INDEX.with_name('.T1029_status.new')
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
