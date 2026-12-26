"""Seal T1131 only. Read back source pins, immutable outcomes and the exact manuscript counts."""
from pathlib import Path
from collections import Counter
import time,subprocess,traceback,hashlib,re,os,fcntl
import t1091_r1_exporter as x
from PIL import Image
from xml.etree import ElementTree
R=x.RUNS;D=x.DOC;O=R/'t1131_clearance';T=R/'t1130_turn'
status=x.ROOT/'stage/docs/RESEARCH_STATUS.md'
def run(g):
    old=status.read_bytes()
    assert b'T1130 ' in old[:80] and b'T1131 ' not in old[:1000]
    assert not any(O.glob('*FAIL*')) and not (O/'STOP').exists() and not (O/'SHA256.txt').exists()
    assert not subprocess.check_output(['systemctl','--user','list-units','stage*.service','--state=running','--no-legend'],text=True).strip()
    def get(k):return x.read(O/(k+'.json'))
    def sha(k):return x.sha(O/(k+'.json'))
    reg,a,b,wp,w,wa,fp,fig=map(get,['REGISTRATION','RESULT','INDEPENDENT','WHEEL_PLAN','WHEEL_RESULT','WHEEL_INDEPENDENT','FIGURE_PLAN','FIGURE'])
    fail=D/'T1131_FAIL_1797598736543365116.json'
    assert 'line 58, in register' in x.read(fail)['trace'] and x.read(fail)['wall_ns']<reg['wall_ns']
    assert reg['split']=='seen TRAIN only' and len(reg['families'])==8 and reg['previous_exits']==45
    assert sha('REGISTRATION')==get('START')['reg']==a['reg']==get('AUDIT_START')['reg']==b['reg']
    assert a['status']=='COMPLETE' and b['status']=='PASS_RECONSTRUCTION'
    assert sha('RESULT')==get('AUDIT_START')['result']==b['result'] and sha('AUDIT_START')==b['start']
    assert sha('WHEEL_PLAN')==get('WHEEL_START')['plan']==w['plan']
    assert sha('WHEEL_RESULT')==get('WHEEL_AUDIT_START')['result']==wa['result'] and sha('WHEEL_AUDIT_START')==wa['start']
    assert sha('WHEEL_CASES')==w['rows']==wa['rows'] and w['summary']==wa['summary']
    assert wa['status']=='PASS_RECOMPUTATION' and wa['mechanical']==w['mechanical']==False
    assert wp['targets']==wa['decision_frames']==w['decision_frames']==384 and wp['prediction_times']==w['forecast_times']==wa['forecast_times']==57600
    assert max(wa['max_error'],w['max_body_error'])<=1e-8
    assert a['mismatch']==b['mismatch']==a['unknown']==b['unknown']==0
    assert a['steps']==b['steps']==268588 and a['rays']==b['rays']==12892224
    assert a['static']==b['static']==630 and a['distances']==b['distances']==32760 and b['checks']['native_beams']==30240
    assert a['geometry_error']==b['errors']['geometry']==0 and b['errors']['numeric']<=1e-8 and a['reward_error']<=5.56e-17
    assert b['groups']==x.digest(get('GROUPS'))
    for start,final in [('START','RESULT'),('AUDIT_START','INDEPENDENT'),('WHEEL_START','WHEEL_RESULT'),
                        ('WHEEL_AUDIT_START','WHEEL_INDEPENDENT'),('FIGURE_PLAN','FIGURE')]:
        u,v=get(start),get(final)
        assert (u['pid'],u['ticks'])==(v['pid'],v['ticks']) and 0<=v['wall_ns']-u['wall_ns']<210*10**9
    assert reg['wall_ns']<get('START')['wall_ns']<=a['wall_ns']<get('AUDIT_START')['wall_ns']<=b['wall_ns']<wp['wall_ns']
    assert wp['wall_ns']<get('WHEEL_START')['wall_ns']<=w['wall_ns']<get('WHEEL_AUDIT_START')['wall_ns']<=wa['wall_ns']<fp['wall_ns']
    retired=set();resources=[]
    for p in [fail,*O.glob('*.json')]:
        z=x.read(p)
        if 'pid' not in z:continue
        assert z['cpu']==[14] and z['actor_updates']==z['optimizer_steps']==z.get('physics',0)==z.get('policy_queries',0)==0
        assert z['closed_loop_benefit']=='NOT_MEASURED' and not any(z[t] for t in ['training_authorized','q_hat_fit','risk_head_fit'])
        pid,t=z['pid'],int(z['ticks']);probe=Path('/proc',str(pid),'stat')
        assert not probe.exists() or int(probe.read_text().rsplit(')',1)[1].split()[19])!=t
        retired.add((pid,t))
        if 'resources' in z:
            r=z['resources'].get('cpu_guard',z['resources'])
            assert r['cpu']==14 and r['sibling']==30 and r['elapsed_s']<=210
            resources.append(r)
    assert len(retired)==8 and len(resources)==7
    assert all(r['resources']['device']=='cuda' and r['resources']['peak_bytes']>0 for r in [a,w])
    compute=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).split()
    assert all(str(pid) not in compute for pid,t in retired)
    for p in [R.parent/'.stage_gpu.lock',R/'.stage_gpu.lock']:
        with p.open('rb') as f:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert fp['source']==x.sha(x.HERE/'t1131_figure.py') and fig['plan']==sha('FIGURE_PLAN')
    for src in (fp,a):
        for k,h in src['sha'].items():assert sha(k)==h
    for ext,h in fig['sha'].items():assert x.sha(O/('clearance.'+ext))==h
    with Image.open(O/'clearance.png') as im:
        assert list(im.size)==fig['size']
        im.verify()
    assert ElementTree.parse(O/'clearance.svg').getroot().tag.endswith('svg')
    cases=get('CASES');wc=get('WHEEL_CASES');pairs=get('PAIRS');groups=get('GROUPS')
    assert len(cases)==192 and cases.keys()==wc.keys()==reg['paths'].keys()==wp['paths'].keys()
    assert sum(z['steps'] for z in cases.values())==268588
    assert sum(z['windows'][0]['steps'] for z in cases.values())==249388
    assert sum(z['windows'][1]['steps'] for z in cases.values())==96000
    assert sum(z['windows'][2]['steps'] for z in cases.values())==153388
    assert not any(z['windows'][1]['active'] for z in cases.values())
    assert all(z['windows'][0]['by_source'][1:]==[0,0,0] for z in cases.values())
    assert [sum(z['windows'][0]['active'] for k,z in cases.items() if k[-3]==s) for s in 'OM']==[49420,48919]
    assert min(t['distance'] for z in cases.values() for t in z['snap']['600'])>=.06247
    assert [min(r['first'][j] for r in cases.values() if r['first'][j]) for j in range(2)]==[690,617]
    for j in [0,1]:
        events=[r['snap'][str(r['first'][j])][j] for r in cases.values() if r['first'][j]]
        assert len(events)==[107,112][j] and not any(r['contact'] for r in events)
        assert [sum(r['source']==a for r in events) for a in [0,-1]]==fig['counts'][j]==[[105,2],[56,56]][j]
        assert sum(r['kind']=='rear_wheel' for r in events)==[0,98][j]
    assert [sum(v['prediction'][1]['label']==tag for v in cases.values()) for tag in ['TP','FN','FP','TN','censored']]==[92,19,0,65,16]
    assert [sum(v['prediction'][2]['label']==tag for v in cases.values()) for tag in ['TP','FN','FP','TN','censored']]==[142,9,4,37,0]
    for k,t in wa['summary'].items():
        for task in ['rear','either']:
            u=t[task]
            assert u['before']==u['after'] and u['added']==u['lost']==0 and not u['corrected']
    missed={k for k,r in cases.items() if r['prediction'][1]['label']=='FN'}
    assert len(missed)==19 and Counter(wc[k]['part'] for k in missed)=={'base':6,'rear_wheel':13}
    assert Counter(k[-1] for k in missed)=={'L':15,'R':4}
    assert Counter((k.split('-')[2],cases[k]['prediction'][2]['label']) for k in missed)=={('W0','TP'):10,('W1','FN'):9}
    assert {v[0] for v in fig['witness']}==missed and len(fig['witness'])==19
    for k,obs,base,plus in fig['witness']:
        z=cases[k]
        assert obs==1000*z['snap'][str(z['first'][1])][1]['distance']<50 and base==z['prediction'][1]['at_event']*1000
        assert plus==1000*wc[k]['at_event'] and 56.99<=plus<66.15
    for side,sz in [('O',8),('M',7)]:
        for a1 in 'LR':
            test=groups[side+a1+'_narrow']
            assert test['n']==sz and test['prediction'][0]==dict(count={'TP':sz},lead100=sz)
            h=groups[side+a1+'_both_front'];assert h['prediction'][0]['lead100']==h['n']==sz-3
    assert len(pairs)==24 and b['directions']==dict(early_tie=9,late_wrong=9,prox_wrong=9,rest_right=7,rest_wrong=2,wrong=9)
    for side,nwrong,nrest in [('O',3,0),('M',6,2)]:
        subset=[u for k,u in pairs.items() if '_'+side+':' in k]
        assert len(subset)==12 and sum(u['wrong'] for u in subset)==nwrong
        assert sum(u['wrong'] and u['rest']< -1e-10 for u in subset)==nrest
    files={p for p in O.rglob('*') if p.is_file()}|set(D.glob('T1131_*'))|set(x.HERE.glob('t1131_*'))
    own=set(files)
    for src in [reg,wp]:
        for k,h in src['pins'].items():
            g.check()
            p=x.ROOT/k
            assert p.is_file() and p.resolve().is_relative_to(x.ROOT) and x.sha(p)==h,k
            files.add(p)
    for name in ['ticks.jsonl.gz','decisions.jsonl']:assert len([p for p in files if p.name==name])==192
    stamp=time.strftime('%Y-%m-%d %H:%M',time.localtime())
    entry=O/'STATUS_ENTRY.md'
    text=stamp+" **T1131 后人首次破线 112 次，98 次最近部件为后轮，接近项由后人直接触发 0 次。预测加入后轮仍漏 19 次。** [报告](day_20261206/global_static_fixed_panel/T1131_CLEARANCE_REPORT.md) · [图](../runs/t817_direction_control/t1131_clearance/clearance.png) · [协议](day_20261206/global_static_fixed_panel/T1131_CLEARANCE_PROTOCOL.md) · [登记前失败](day_20261206/global_static_fixed_panel/T1131_REGISTRATION_NOTE.md) · [逐条原件](../runs/t817_direction_control/t1131_clearance/CASES.json) · [分项](../runs/t817_direction_control/t1131_clearance/PAIRS.json) · [独审](../runs/t817_direction_control/t1131_clearance/INDEPENDENT.json) · [追加登记](day_20261206/global_static_fixed_panel/T1131_WHEEL_NOTE.md) · [后轮独审](../runs/t817_direction_control/t1131_clearance/WHEEL_INDEPENDENT.json) · [本地读回](../runs/t817_direction_control/t1131_clearance/LOCAL_READBACK.json) · [SHA-256](../runs/t817_direction_control/t1131_clearance/SHA256.txt)\n\n只读 T1130 已见 8 族 192 条。交回时均未跌破双人 50 mm，后人最早仅 34 ms 后破线。第 101 步至终止的 98,339 个非零接近惩罚步全由前人触发。等长无碰错选 9/24 的接近项均在交回后偏向未达标臂，其余九项合计仍错 2/9。用行人真值和两拍车姿差在 1.2 s 预测未来 0.6 s，后方 92 命中、19 漏报、0 误报、65 正确排除、16 删失。窄组 10 个后方漏报被前方报警掩盖，宽组 9 个同时为联合漏报。窄组自然后碰的两种转向 30 条前方破线均提前至少 200 ms 识别，该子集无阴性。后轮追加投影未补回任何漏报。首版登记常量少一位，登记前拦截，单独更正入口后主路及附加项独审通过。两项分离与改善目标均未过。零积分、零策略调用、零拟合、Actor 更新 0，闭环收益未测，NO-GO。远端未核。\n\n下一候选在同一真实破线步用实测车姿替换外推，分开纵移、横移、偏航及几何近似误差，保留误报和阴性对照。若运动误差主导再提出单一动作条件预测验证。尚未登记，不重跑 T1131，不发新布局。\n\n"
    with entry.open('x') as wfile:wfile.write(text)
    files.add(entry);own.add(entry)
    links=[]
    listing=O/'SHA256.txt';receipt=O/'LOCAL_READBACK.json'
    for p in [entry,*D.glob('T1131_*.md')]:
        for url in re.findall(r'\]\(([^)]+)\)',p.read_text()):
            path=((status.parent if p==entry else p.parent)/url).resolve()
            assert path.is_relative_to(x.ROOT)
            links.append(path)
            if path in (listing,receipt):continue
            assert path.exists(),path
            if path.is_file():files.add(path)
    with listing.open('x') as w:
        for p in sorted(files):
            g.check()
            assert p.is_file() and p.resolve().is_relative_to(x.ROOT)
            w.write(x.sha(p)+'  '+str(p.relative_to(x.ROOT))+'\n')
    lines=listing.read_text().splitlines()
    assert len(set(lines))==len(files)==len(lines)
    for line in lines:
        g.check()
        h,k=line.split('  ',1)
        with (x.ROOT/k).open('rb') as fp:
            dig=hashlib.sha256()
            while buf:=fp.read(131072):dig.update(buf)
        assert dig.hexdigest()==h,k
    size=sum(p.stat().st_size for p in own|{listing})+len(text.encode())
    assert size+65536<reg['cap']['bytes']==32*2**20
    x.write(receipt,dict(status='PASS_LOCAL_READBACK',decision='NO-GO',precheck_failure=fail.name,main_audit=b['status'],wheel_audit=wa['status'],
        rear_separation='FAIL',wheel_improvement='FAIL',files=len(files),links=len(links),sha256_list=x.sha(listing),
        byte_budget=reg['cap']['bytes'],bytes_including_code_docs_status_before_receipt=size,report_sha=x.sha(D/'T1131_CLEARANCE_REPORT.md'),
        status_entry_sha=x.sha(entry),prior_status_sha=x.sha(status),retired=sorted(retired),cpu_guard_samples=sum(r['samples'] for r in resources),
        waits=sum(r['waits'] for r in resources),min_free_GiB=min(r['minimum_available_GiB'] for r in resources),gpu=a['resources']['device'],
        gpu_peak_bytes=a['resources']['peak_bytes'],gpu_remaining_compute_processes=len(compute),physics=0,policy_queries=0,
        seen_families=8,trajectories=192,rows_per_route=268588,rays_per_route=12892224,static_poses_per_route=630,
        active_steps_from_101=98339,active_source_rear=0,first_rear=112,first_rear_wheel=98,silent_at_rear=56,front_at_rear=56,
        rear_tp=92,rear_fn=19,rear_fp=0,rear_tn=65,rear_censored=16,recovered_wheel=0,union_hidden_rear_misses=10,
        wrong_equal_clean=9,wrong_proximity=9,wrong_remaining_terms=2,resources=g.stats(),**x.identity(),**x.BASE))
    with (O/'RECEIPT.sha256').open('x') as w:
        for p in (listing,receipt):w.write(x.sha(p)+'  '+str(p.relative_to(x.ROOT))+'\n')
    for p in [O/'RECEIPT.sha256',listing]:
        subprocess.run(['sha256sum','--check','--quiet',str(p)],check=True,cwd=x.ROOT)
    assert all(p.exists() for p in links)
    tmp=O/'status.publish'
    with tmp.open('xb') as w:
        w.write(text.encode()+old);w.flush();os.fsync(w.fileno())
    tmp.chmod(status.stat().st_mode&0o777)
    g.check(True)
    assert status.read_bytes()==old
    os.replace(tmp,status)
    assert status.read_bytes()==entry.read_bytes()+old
    print(receipt.read_text())
if __name__=='__main__':
    with x.locked(),(x.RUNS.parent/'.stage_native_exclusive.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:run(x.Guard())
        except BaseException:
            x.write(O/f'SEAL_FAIL_{time.time_ns()}.json',dict(trace=traceback.format_exc(),**x.identity(),**x.BASE))
            raise
