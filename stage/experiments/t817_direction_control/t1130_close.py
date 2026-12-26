"""Close the one T1130 service, record the failed audit and the bounded aggregation continuation."""
import json,os,time,hashlib,subprocess,fcntl,re,traceback
from pathlib import Path
from xml.etree import ElementTree
from PIL import Image
import t1091_r1_exporter as x
O=x.RUNS/'t1130_turn'
A=O/'analysis'
D=x.DOC
status=x.ROOT/'stage/docs/RESEARCH_STATUS.md'
def run(g):
    old=status.read_bytes()
    assert b'T1129 ' in old[:80] and b'T1130 ' not in old[:1000]
    assert not (O/'STOP').exists() and not (O/'SHA256.txt').exists()
    assert [p.name for p in O.rglob('*FAIL*')]==['AUDIT_FAIL_1797597758312152399.json']
    assert not subprocess.check_output(['systemctl','--user','list-units','stage*.service','--state=running','--no-legend'],text=True).strip()
    def get(k):return x.read(O/(k+'.json'))
    def sha(k):return x.sha(O/(k+'.json'))
    pre=D/'T1130_TURN_AUTH.json'
    assert x.sha(pre)=='6a12185391a59f8b50f1cc0cf22acf370076e3cdfb30856db6d9f84efc39b91a'
    auth=x.read(pre);reg=get('REGISTRATION');cold=get('cold/RESULT')
    service=get('SERVICE');exit=get('SERVICE_EXIT');s=exit['service']
    assert exit['service_identity']==service and service['pre_sha']==x.sha(pre)
    assert s['Result']=='success' and s['ExecMainStatus']=='0' and s['MainPID']=='0' and s['SubState']=='exited'
    assert int(s['ExecMainPID'])==service['pid'] and s['InvocationID']=='52bb30e8a149456abe872ab055a5c5b4'
    assert s['KillMode']=='control-group' and s['AllowedCPUs']=='8-15 24-31'
    assert int(s['MemoryPeak'])<=int(s['MemoryMax'])==16*2**30
    elapsed=(int(s['ExecMainExitTimestampMonotonic'])-int(s['ExecMainStartTimestampMonotonic']))/1e6
    assert 0<elapsed<auth['wall']==7200
    assert subprocess.check_output(['systemctl','--user','show',service['unit'],'-p','ActiveState','--value'],text=True).strip()=='inactive'
    retired=set()
    def identity(row):
        p,t=int(row['pid']),int(row['ticks'])
        f=Path('/proc',str(p),'stat')
        assert not f.exists() or int(f.read_text().rsplit(')',1)[1].split()[19])!=t
        retired.add((p,t))
    for r in (auth['registrar'],service,exit,reg['registered'],get('cold/AUTH')):identity(r)
    resources=[auth['resources'],exit['resource']]
    assert reg['cards']==auth['cards'] and len(set(get('split_manifest')['TRAIN']))==8
    assert reg['units']==x.sha(O/'FIELD_UNIT_MAP.json')=='abb2b2e0235c57f73ad8d6a1a80acd48b825a39ddcd649c92d0cc3a05000c89c'
    assert reg['zero']==sha('zero/RESULT')==sha('verify/RESULT') and len(get('zero/RESULT')['cards'])==64
    for role in ('zero','verify'):
        z=get(role+'/RESOURCE');identity(z['parent']);resources.append(z)
        assert z['elapsed_s']<1780 and len(list((O/role).glob('*/ASSEMBLY.json')))==64
    assert len(list((O/'physical').glob('slot*/*/ASSEMBLY.json')))==128
    assert cold['source_sha']==sha('cold/AUTH') and cold['status']=='PASS'
    assert cold['episodes']==192 and cold['new_episodes']==128 and cold['prefixes']==128 and cold['physics_added']==0
    assert cold['steps']==cold['reward_checks']==268588 and cold['new_steps']==181801
    assert cold['frames']==2731 and cold['contact_ticks']==94 and cold['post_only_disagreements']==90
    stats=[];mem=[]
    for d in (O/'physical',O/'cold/fresh'):
        physical=d.name=='physical'
        h=sha('REGISTRATION' if physical else 'cold/AUTH')
        st=x.read(d/'SAMPLING.json')
        assert st['ledger_sha256']==x.sha(d/'ISOLATION.jsonl') and st['cpus']==auth['cpu']
        rows=[json.loads(y) for y in (d/'ISOLATION.jsonl').read_text().splitlines()]
        assert rows[0]['event']=='monitor' and rows[0]['cpu']==14 and rows[-1]['event']=='complete'
        assert st['samples']==rows[-1]['samples'] and st['overlap_samples']==rows[-1]['overlap_samples']==0
        assert st['pauses']==st['resumes']==0 and not any(r['event']=='monitor_move' for r in rows)
        batches=[r for r in rows if r['event']=='batch']
        assert len(batches)==1 and batches[0]['slots']==list(range(16)) and batches[0]['mem_available_gib']>=18
        mem.append(batches[0]['mem_available_gib'])
        def match(r,path):
            u=x.read(path/'START.json')
            assert u['cpu']==[r['cpu']] and u['pid']==r['pid'] and int(u['ticks'])==int(r['ticks']) and u['auth']==h
            identity(u)
        match(rows[0],d)
        counts=0
        for i in range(16):
            g.check()
            slot=d/f'slot{i}'
            begin,finish=[r for r in rows if r.get('slot')==i and r['event'] in ('spawn','exit')]
            assert begin['event']=='spawn' and finish['event']=='exit' and finish['code']==0
            assert begin['cpu']==auth['cpu'][i] and begin['ns']<finish['ns']
            core=begin['cpu']%16
            assert Path(f'/sys/devices/system/cpu/cpu{core}/topology/thread_siblings_list').read_text().strip()==f'{core},{core+16}'
            match(begin,slot);match(finish,slot)
            v=x.read(slot/'RESULT.json')
            if physical:
                assert (slot/'steps.u8').read_bytes()==b'1'*v['steps']
                assert len(v['costs'])==8 and sum(v['costs'].values())==v['steps']<=14400
                assert all(x.read(slot/k/'DONE.json')['steps']==val for k,val in v['costs'].items())
            else:
                assert v['new_steps']==get(f'physical/slot{i}/RESULT')['steps']
                assert v['episodes']==12 and v['new_episodes']==v['prefixes']==8 and v['steps']<=21600
            counts+=v['steps']
        if physical:assert counts==get('physical/END')['steps']==cold['new_steps']<=auth['cap']
        else:assert counts==cold['steps']<=345600
        stats.append(st)
    plan,res,failed,start,cont,cs,b,fp,fig=map(get,['analysis/PLAN','analysis/RESULT','AUDIT_FAIL_1797597758312152399','analysis/AUDIT_START',
             'analysis/CONTINUATION_PLAN','analysis/CONTINUATION_START','analysis/INDEPENDENT','FIGURE_PLAN','FIGURE'])
    for row in (plan,res,failed,start,cont,cs,b,fp,fig):
        identity(row)
        assert row['cpu']==[14] and row.get('actor_updates',0)==row.get('optimizer_steps',0)==0
        if 'resources' in row:resources.append(row['resources'].get('cpu_guard',row['resources']))
    for first,last in [(plan,res),(start,failed),(cs,b),(fp,fig)]:
        assert (first['pid'],first['ticks'])==(last['pid'],last['ticks']) and 0<=last['wall_ns']-first['wall_ns']<210*10**9
    assert len(retired)==44
    assert all(r['cpu']==14 and r['sibling']==30 and r['elapsed_s']<210 for r in resources)
    assert b['sha']==start['sha'] and b['start']==sha('analysis/AUDIT_START')
    assert b['continuation_plan']==cs['plan_sha']==sha('analysis/CONTINUATION_PLAN') and b['continuation_start']==sha('analysis/CONTINUATION_START')
    assert b['status']=='PASS_CONTINUED_AGGREGATION' and b['first_audit']=='FAILED_GROUP_ASSERTION' and b['decision_targets']==320
    assert b['aggregation_max_error']<=1e-8 and b['out_fixed']==b['out_unforced']==b['out_query']==0 and b['support_ok']
    assert b['engineering']==res['engineering']=='FAIL' and res['actor_gate']=='NO-GO'
    assert b['new_frames']==1847 and b['old_frames']==884 and b['new_steps']==181801 and b['old_steps']==86787
    for k,h in b['sha'].items():assert sha('analysis/'+k)==h
    for k,h in fp['sha'].items():assert sha('analysis/'+k)==h
    assert fig['plan']==sha('FIGURE_PLAN') and fp['source']==x.sha(x.HERE/'t1130_figure.py')
    for ext,h in fig['sha'].items():assert x.sha(O/('turn.'+ext))==h
    with Image.open(O/'turn.png') as im:
        assert list(im.size)==fig['size']
        im.verify()
    assert ElementTree.parse(O/'turn.svg').getroot().tag.endswith('svg')
    assert fig['counts']==[[14,4,12,2],[0,16,11,5],[0,12,20,0],[14,4,12,2],[0,16,11,5],[0,14,16,2]]
    cases=get('analysis/CASES');pairs=get('analysis/PAIRS');speed=get('analysis/SPEED')
    assert sum(len(row[a]['support']) for row in cases.values() for a in row)==2731
    assert sum(bool(v['contact']) for row in cases.values() for v in row.values())==94
    flips=[(n,r['fast']) for group in speed.values() for n,r in group.items() if r['G_order']=='opposite']
    assert flips==[('T1109-F0005-W1-V0_M','T1109-F0005-W1-V1_M')]
    for n,v in zip(flips[0],fig['witness'],strict=True):
        assert v==[min(cases[n][a]['mm']) for a in 'LR']+[pairs[n]['R-L']['G']]
        assert [a for a in 'NLR' if cases[n][a]['full']]==['L']
    counts=[0]*7;witness=[]
    for side in 'OM':
        z=res['sides'][side]
        assert z['swaps']['LR']['swap']==z['swaps']['NLR']['swap']==0
        for key,row in z['contrasts'].items():
            u,v=row['clean'],row['full']
            assert u['common'][0]==u['n']==u['tail_proximity'][2]
            parts=[u['n'],u['G'][2],u['G_minus_tail_proximity'][2],v['n'],v['G'][2],v['G_minus_tail_proximity'][2]]
            for i,val in enumerate(parts):counts[i]+=val
            subset=[k for k,r in cases.items() if k[-1]==side and all(r[a]['complete_clean'] for a in (key[0],key[-1])) and r[key[0]]['full']!=r[key[-1]]['full']]
            wrong=[k for k in subset if pairs[k][key]['G']*pairs[k][key]['full']< -1e-10]
            assert b['diagnostic'][side]['equal_clean'][key]==dict(n=len(subset),wrong=sorted(wrong))
            counts[6]+=len(subset);witness.extend(wrong)
        narrow=[v for k,v in cases.items() if k[-1]==side and '-W0-' in k and v['N']['end']=='rear']
        assert len(narrow)==(8 if side=='O' else 7) and not any(r[a]['full'] for r in narrow for a in 'LR')
    assert counts==[60,51,0,30,14,9,24] and len(witness)==9
    assert res['resources']['device']=='cuda' and res['resources']['peak_bytes']>0
    compute=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).split()
    assert all(str(pid) not in compute for pid,t in retired)
    files={p for p in O.rglob('*') if p.is_file()}|set(D.glob('T1130_*'))|set(x.HERE.glob('t1130_*'))
    own=set(files)
    for pin in (auth['pins'],reg['sources'],get('cold/AUTH')['pins'],plan['pins'],cont['pins']):
        for k,h in pin.items():
            g.check()
            p=x.ROOT/k
            assert p.is_file() and p.resolve().is_relative_to(x.ROOT) and x.sha(p)==h,k
            files.add(p)
    for name in ('ticks.jsonl.gz','decisions.jsonl','DONE.json'):assert len([p for p in files if p.name==name])==192
    stamp=time.strftime('%Y-%m-%d %H:%M',time.localtime())
    entry=O/'STATUS_ENTRY.md'
    text=stamp+" **T1130 五拍反向转向已完成，工程门失败。窄组自然后碰原卡 8 例、反射 7 例，两个方向均无全程双人 50 mm 达标。** [报告](day_20261206/global_static_fixed_panel/T1130_TURN_REPORT.md) · [图](../runs/t817_direction_control/t1130_turn/turn.png) · [协议](day_20261206/global_static_fixed_panel/T1130_TURN_PROTOCOL.md) · [原件](../runs/t817_direction_control/t1130_turn/physical/) · [逐对](../runs/t817_direction_control/t1130_turn/analysis/PAIRS.json) · [逐步独审](../runs/t817_direction_control/t1130_turn/cold/RESULT.json) · [首次失败](../runs/t817_direction_control/t1130_turn/AUDIT_FAIL_1797597758312152399.json) · [接续登记](day_20261206/global_static_fixed_panel/T1130_TURN_CONTINUATION.md) · [接续独审](../runs/t817_direction_control/t1130_turn/analysis/INDEPENDENT.json) · [本地读回](../runs/t817_direction_control/t1130_turn/LOCAL_READBACK.json) · [SHA-256](../runs/t817_direction_control/t1130_turn/SHA256.txt)\n\n8 个已见 TRAIN 族，原卡与反射各 32。新采 128 条 181,801 步，复用 64 条。各侧自然控制均 14 后碰、4 前碰、2 达标。L/R 均零后碰，原卡分别转前碰 8/14、5/14，救回 2/14、0/14，反射分别转前碰 7/14、4/14，救回 3/14、0/14。慢快唯一达标互换各 0/16。唯一 G 反转为反射 F0005 宽组，慢快都只有 L 达标。真实 G 在 60 个接触差异比较中偏碰 51，算术去尾段接近项后 0，等长无碰达标差异仍错 9/24。首次独审混淆运动方向位与反射批次，逐例逐对通过后分组失败。按原卡身份和反射关系补审通过，未重跑。2,731 个指令及查询各零超距，原支持、风险和 Q 门仍未过。本轮冻结反事实，未拟合、Actor 更新 0、闭环收益未测，NO-GO。远端未核。\n\n下一候选仅在已见轨迹定位首次破线部件、方向和时刻，区分交回前的几何风险与尾段暴露，并核共同窗接近项为何与最小净空冲突。先登记无积分诊断，再决定是否做单一分段驱动对照。未登记新实验，不重跑旧任务或使用新布局。\n\n"
    with entry.open('x') as w:w.write(text)
    files.add(entry);own.add(entry)
    links=[]
    listing=O/'SHA256.txt';receipt=O/'LOCAL_READBACK.json'
    for p in [entry,*D.glob('T1130_*.md')]:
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
    assert size+65536<auth['bytes_limit']==256*2**20
    x.write(receipt,dict(status='PASS_LOCAL_READBACK',decision='NO-GO',engineering='FAIL',audit=b['status'],failed=b['first_audit'],step_audit=cold['status'],
        files=len(files),links=len(links),sha256_list=x.sha(listing),byte_budget=auth['bytes_limit'],bytes_including_code_docs_status_before_receipt=size,
        report_sha=x.sha(D/'T1130_TURN_REPORT.md'),status_entry_sha=x.sha(entry),prior_status_sha=x.sha(status),retired=sorted(retired),elapsed_service_s=elapsed,
        service_peak_bytes=int(s['MemoryPeak']),cpu_guard_samples=sum(r['samples'] for r in resources),worker_monitor_samples=sum(r['samples'] for r in stats),
        overlaps=sum(r['overlap_samples'] for r in stats),waits=sum(r['waits'] for r in resources),batch_start_min_free_GiB=min(mem),gpu=res['resources']['device'],
        gpu_peak_bytes=res['resources']['peak_bytes'],gpu_remaining_compute_processes=len(compute),new_steps=b['new_steps'],new_episodes=128,reused_episodes=64,
        new_trajectory_queries=b['new_frames'],reused_queries=b['old_frames'],step_reconstructions=cold['steps'],support_outside=[0,0],collision_discordant=counts[0],
        prefers_collision=counts[1],arithmetic_only_remaining=counts[2],full_discordant=counts[3],prefers_below=counts[4],equal_clean_comparisons=counts[6],
        equal_clean_wrong=len(witness),unique_swaps_each_side=0,seen_families=8,resources=g.stats(),**x.identity(),**x.BASE))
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
