"""Seal the T1128 factory and mask readouts and publish a fail-closed status without editing prior evidence."""
import os,time,re,fcntl,subprocess,hashlib,traceback
from pathlib import Path
import t1091_r1_exporter as x
O=x.RUNS/'t1128_factory'
D=x.DOC
status=x.ROOT/'stage/docs/RESEARCH_STATUS.md'
def run(g):
    old=status.read_bytes()
    assert b'T1127 ' in old[:80] and b'T1128 ' not in old[:1000]
    assert not (O/'SHA256.txt').exists() and not list(O.glob('*FAIL*'))
    assert not subprocess.check_output(['systemctl','--user','list-units','stage*.service','--state=running','--no-legend'],text=True).strip()
    def get(name):return x.read(O/(name+'.json'))
    def sha(name):return x.sha(O/(name+'.json'))
    reg,tr=get('REGISTRATION'),get('TRACE')
    a,b=get('RESULT'),get('INDEPENDENT')
    m,n=get('MASKS'),get('MASKS_INDEPENDENT')
    for start,field,result,plan in [
        ('START','reg_sha',tr,'REGISTRATION'),('COMPARE_START','plan_sha',a,'COMPARE_PLAN'),
        ('AUDIT_START','result_sha',b,'RESULT'),('MASK_START','plan_sha',m,'MASK_PLAN'),
        ('MASK_AUDIT_START','result_sha',n,'MASKS')]:
        s=get(start)
        assert s[field]==result[field]==sha(plan)
        assert (s['pid'],s['ticks'])==(result['pid'],result['ticks'])
        assert get(plan)['wall_ns']<=s['wall_ns']<=result['wall_ns']
    assert reg['name']=='T1109-F0003-W0-V0' and reg['seen_only'] and reg['cap']['assembly']==1
    assert tr['entrypoints_blocked'] and not tr['blocked_calls'] and tr['times']==[[0.,0,0]]*2
    assert tr['events']==b['raw_events']==len((O/'events.jsonl').read_text().splitlines())==len(a['assembly_order'])==10
    assert tr['events_sha']==x.sha(O/'events.jsonl') and tr['frame_sha']==sha('FRAME')
    assert tr['zero_frame']==tr['zero_reference'] and tr['scene']==tr['scene_reference']
    assert get('FRAME')['time']==get('FRAME')['step']==0 and tr['same_limits']
    assert a['trace_sha']==b['trace_sha']==sha('TRACE') and a['array_sha']==x.sha(O/'SUPPORT.npy')
    assert tr['selections'][0]['chosen']=='reference.mjb' and len(tr['selected_calls'])==1
    assert set(tr['snapshots'])=={p.stem for p in O.glob('*.mjb')}=={'selected','base','patched','final'}
    for k,j in tr['snapshots'].items():
        p=O/(k+'.mjb')
        assert x.sha(p)==j['sha']==a['model_sha']['selected' if k=='base' else k] and p.stat().st_size==j['size']
        assert j['fields']['ctrl'][:2]==[[-.5235987756,.5235987756]]*2 and j['fields']['dt']==.002
        v=6800 if k in ('base','selected') else 2400
        assert [r[0] for r in j['fields']['gain']]==[v,v,35,35]
    assert a['model_sha']['selected']==reg['reference'] and a['archived_T444_identical'] and b['archived_T444_bytes_match']
    assert a['model_sha']['patched']=='349c988bbdf19a6557be9c86070d8515a088f98b3a14dcb20de5e36730f6f3b8'
    assert a['status']=='FAIL_FACTORY_WITNESS' and b['status']=='PASS_INDEPENDENT_AUDIT' and b['witness']=='FAIL'
    assert len(a['checks'])==12 and [k for k,v in a['checks'].items() if not v]==['geometry']
    assert a['seen_reset_limits']==b['reset_contracts']=={'t1109_fork':32,'t1124_two':32}
    assert b['commands']==[r['target'] for r in tr['commands']]==[r['unclipped'] for r in tr['commands']]
    assert a['command_max_error']==b['command_max_error']==0 and a['bare_clips']==b['negative_control_clips']==[[False,True,False,False],[True,False,False,False]]
    assert b['raw_models']==4 and b['projection_count']==a['projections']==75712 and b['max_projection_error']<=1.e-10
    assert b['directional_delta']==a['max_shape_delta']==[0.]*4 and b['max_structural_errors']==[0,2,2,2]
    assert all(v==({} if k=='bare' else {'geom_conaffinity':2.}) for k,v in a['geometry_differences'].items())
    assert m['status']=='PASS_LOADER_CONTROLS' and n['status']=='PASS_INDEPENDENT_BITSET_AND_LOADER_AUDIT'
    assert m['prior_gate']==n['prior_entry']=='FAIL_UNCHANGED' and get('MASK_PLAN')['post_hoc']
    assert m['contract_sha']==sha('ASSEMBLY_CONTRACT') and len(get('ASSEMBLY_CONTRACT'))==n['config_fields_per_model']==54
    assert n['final_post_checks']==5 and m['card_position_check'] and m['wrong_hash_rejected']
    assert n['all_vehicle_post_sets_equal'] and m['post_pairs_unchanged'] and n['bitset_pairs']==5512
    for k,j in m['models'].items():
        counts=n['counts'][k]
        assert j['ngeom']==53 and len(j['per_pair'])==counts['total_pairs']==1378
        assert counts['changed']==counts['exclusions']==counts['explicit']==0
        assert len(j['vehicle_posts'])==counts['post_pairs']==130 and j['per_pair']==m['models']['bare']['per_pair']
        assert all(o['ct'] in (0,1) for o in j['geoms'])
        assert counts['changed_indices']==[q['id'] for q in j['geoms'] if q['ca']==3]==([] if k=='bare' else list(range(1,22)))
        assert counts['condim_indices']==([0,25,27,29,31] if k in ('patched','final') else [])
        c=m['model_controls'][k]
        assert c['file']==(k=='patched') and c['configuration']==(k in ('patched','final'))
        assert len(c['fields'])=={'bare':10,'selected':3,'patched':0,'final':0}[k]
    assert len(m['models'])==4 and n['baseline_vs_final']['posts']=={'added':0,'removed':0,'retained':130}
    assert a['resources']['device']=='cuda' and a['resources']['peak_bytes']==3355648
    retired=set();resources=[]
    for p in O.glob('*.json'):
        rec=x.read(p)
        if 'pid' not in rec:
            assert p.stem in {'FRAME','ASSEMBLY_CONTRACT'}
            continue
        assert rec.get('optimizer_steps',0)==rec.get('policy_calls',0)==0 and not rec.get('training_authorized')
        assert rec['cpu']==[14] and rec.get('actor_updates',0)==rec.get('physics',0)==0
        pid,t=rec['pid'],rec['ticks']
        fp=Path('/proc',str(pid),'stat')
        assert not fp.exists() or int(fp.read_text().rsplit(')',1)[1].split()[19])!=t
        retired.add((pid,t))
        if 'resources' in rec:
            res=rec['resources'].get('cpu_guard',rec['resources'])
            assert res['cpu']==14 and res['sibling']==30 and res['elapsed_s']<210 and res['waits']==0
            resources.append(res)
    assert len(retired)==len(resources)==8
    compute=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).split()
    assert all(str(pid) not in compute for pid,t in retired)
    stamp=time.strftime('%Y-%m-%d %H:%M',time.localtime())
    entry=O/'STATUS_ENTRY.md'
    text=stamp+""" **T1128 原生限位差已定位。预设几何门失败，逐对许可与加载保护补充独审通过。** [报告](day_20261206/global_static_fixed_panel/T1128_FACTORY_REPORT.md) · [主协议](day_20261206/global_static_fixed_panel/T1128_FACTORY_PROTOCOL.md) · [装配原件](../runs/t817_direction_control/t1128_factory/TRACE.json) · [比较](../runs/t817_direction_control/t1128_factory/RESULT.json) · [独审](../runs/t817_direction_control/t1128_factory/INDEPENDENT.json) · [补充登记](day_20261206/global_static_fixed_panel/T1128_MASK_NOTE.md) · [逐对原件](../runs/t817_direction_control/t1128_factory/MASKS.json) · [补充独审](../runs/t817_direction_control/t1128_factory/MASKS_INDEPENDENT.json) · [加载检查](../experiments/t817_direction_control/t1128_guard.py) · [读回](../runs/t817_direction_control/t1128_factory/LOCAL_READBACK.json) · [SHA-256](../runs/t817_direction_control/t1128_factory/SHA256.txt)

已见 TRAIN 单卡一次零积分装配。工厂在构造前选择 reference.mjb，前轮已为 ±0.5235987756 rad，补丁将增益 6800 调至 2400，范围不变。裸文件 ±0.45 rad 会误判两侧内轮裁切。四模型 75,712 个局部支撑值跨模型差为 0，结构比较中 21 件接收掩码不同。补充逐一核对 5,512 对，原始许可无增删，车与五柱均为 130/155，不能外推接触求解或动力学等价。独立加载须用 patched.mjb 与 T444 解压原件双重核验，摆卡后另核 54 项及五柱。下一候选仅为同族原卡与反射卡的逐卡零帧和双向命令核验，未登记，未发物理。真实 G 冲突、后碰转前碰、50 mm、唯一互换、风险头、Q 与支持门仍待解决。无新增积分、策略前向、拟合或 Actor 更新，闭环收益未测，训练 NO-GO。远端未核。

"""
    with entry.open('x') as w:w.write(text)
    files={p for p in O.rglob('*') if p.is_file()}|set(D.glob('T1128_*'))|set(x.HERE.glob('t1128_*.py'))
    own=set(files)
    for plan in ('REGISTRATION','COMPARE_PLAN','MASK_PLAN'):
        for k,h in get(plan)['pins'].items():
            g.check()
            p=x.ROOT/k
            assert p.is_file() and p.resolve().is_relative_to(x.ROOT) and x.sha(p)==h,k
            files.add(p)
    links=[]
    listing=O/'SHA256.txt';receipt=O/'LOCAL_READBACK.json'
    for p in [entry,*D.glob('T1128_*.md')]:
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
    mask_files=set(O.glob('MASK*.json'))|{O/'ASSEMBLY_CONTRACT.json',D/'T1128_MASK_NOTE.md',x.HERE/'t1128_guard.py'}|set(x.HERE.glob('t1128_masks*.py'))
    mask_size=sum(p.stat().st_size for p in mask_files)
    assert mask_size<get('MASK_PLAN')['new_bytes']==4*2**20
    assert size+65536<reg['cap']['bytes']==64*2**20
    x.write(receipt,dict(status='PASS_LOCAL_READBACK',decision='NO-GO',witness=a['status'],audit=b['status'],
        supplementary_audit=n['status'],prior_entry=n['prior_entry'],mask_supplement_bytes=mask_size,
        files=len(files),links=len(links),sha256_list=x.sha(listing),byte_budget=reg['cap']['bytes'],bytes_including_code_docs_status_before_receipt=size,
        report_sha=x.sha(D/'T1128_FACTORY_REPORT.md'),status_entry_sha=x.sha(entry),retired=sorted(retired),cpu_guard_samples=sum(r['samples'] for r in resources),
        waits=sum(r['waits'] for r in resources),min_free_GiB=min(r['minimum_available_GiB'] for r in resources),gpu=a['resources']['device'],
        gpu_peak_bytes=a['resources']['peak_bytes'],gpu_remaining_compute_processes=len(compute),physics=0,policy_calls=0,assembly=1,models=4,
        reset_contracts=b['reset_contracts'],events=tr['events'],projections=b['projection_count'],bitset_pairs=n['bitset_pairs'],
        vehicle_post_pairs_each=130,contract_fields=54,negative_controls_rejected=4,commands=2,plans=3,
        resources=g.stats(),**x.identity(),**x.BASE))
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
