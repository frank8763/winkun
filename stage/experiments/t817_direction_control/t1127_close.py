"""Seal the three T1127 readouts and publish a fail-closed status without editing prior evidence."""
import os,time,re,fcntl,subprocess,hashlib,traceback
from pathlib import Path
import t1091_r1_exporter as x
O=x.RUNS/'t1127_mirror'
D=x.DOC
status=x.ROOT/'stage/docs/RESEARCH_STATUS.md'
def run(g):
    old=status.read_bytes()
    assert b'T1126 ' in old[:80] and b'T1127 ' not in old[:1000]
    assert not (O/'SHA256.txt').exists() and not list(O.glob('*FAIL*'))
    assert not subprocess.check_output(['systemctl','--user','list-units','stage*.service','--state=running','--no-legend'],text=True).strip()
    def get(name):return x.read(O/(name+'.json'))
    def sha(name):return x.sha(O/(name+'.json'))
    a,b=get('RESULT'),get('INDEPENDENT')
    c,d=get('STATIC'),get('STATIC_INDEPENDENT')
    e,f=get('LIMIT'),get('LIMIT_INDEPENDENT')
    assert get('START')['reg']==a['reg_sha']==sha('REGISTRATION')
    assert get('AUDIT_START')['result_sha']==b['result_sha']==sha('RESULT')
    assert get('STATIC_START')['plan_sha']==c['plan_sha']==sha('STATIC_PLAN')
    assert get('STATIC_AUDIT_START')['static_sha']==d['static_sha']==sha('STATIC')
    assert get('LIMIT_START')['plan_sha']==e['plan_sha']==sha('LIMIT_PLAN')
    assert get('LIMIT_AUDIT_START')['result_sha']==f['result_sha']==sha('LIMIT')
    assert a['all_supported'] and b['status']=='PASS_INDEPENDENT_RECONSTRUCTION' and b['support_gate']=='PASS'
    assert [i['count'] for i in b['arms']]==[1,2] and [i['near_rows'] for i in b['arms']]==[1,3]
    assert [i['near_by_decision'] for i in b['arms']]==[{'5':1},{'5':3}] and not b['joint_families']
    assert b['rows']==4437 and b['unique']==677 and b['rank']==644 and b['complete_train_rows']==709 and b['train_rows']==2214
    assert b['max_error']==0 and a['threshold']==.0618029965255788
    assert sum(v[0] for v in b['reflected_by_original_sign'].values())==636
    assert c['status']=='FAIL_STATIC' and d['entry']=='FAIL' and d['status']=='PASS_INDEPENDENT_STATIC_AUDIT'
    assert c['max_limit_error']==d['max_limit_error']==.0735987756 and d['no_clips_and_symmetric']==32
    assert c['rays']==d['rays']==1536 and c['body_pairs']==d['pairs_checked']==4160 and c['static_calls']==d['static_calls']==32
    assert len(c['cards'])==len(d['checked_cards'])==64 and all(v['passed'] for v in d['checked_cards'].values())
    assert len(c['pairs'])==32 and all(c['pairs'].values()) and c['role_mismatches']==d['role_errors']==0
    assert d['max_ray_error_m']<4.45e-15 and f['status']=='PASS_LIMIT_RECONSTRUCTION' and f['entry']=='FAIL_UNCHANGED'
    assert f['old_steps']==e['steps_read']==38400 and e['window_steps']==22400 and len(e['rows'])==64
    assert f['max_error']==0 and e['binary_ctrl'][:2]==[[-.45,.45]]*2 and e['native_ctrl'][:2]==[[-.5235987756,.5235987756]]*2
    for name,steps in [('L',16000),('H',6400)]:
        v=f['summary'][name]
        assert v['registered_matches']==steps==v['steps'] and v['bare_matches']==0 and v['rf_ever_outside_bare']==0
    retired=set();resources=[]
    for p in O.glob('*.json'):
        rec=x.read(p)
        assert rec['cpu']==[14] and rec.get('actor_updates',0)==rec.get('physics',0)==0
        pid,t=rec['pid'],rec['ticks']
        fp=Path('/proc',str(pid),'stat')
        assert not fp.exists() or int(fp.read_text().rsplit(')',1)[1].split()[19])!=t
        retired.add((pid,t))
        if 'resources' in rec:
            res=rec['resources'].get('cpu_guard',rec['resources'])
            assert res['cpu']==14 and res['sibling']==30 and res['elapsed_s']<210 and res['waits']==0
            resources.append(res)
    assert len(retired)==len(resources)==9
    compute=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).split()
    assert all(str(pid) not in compute for pid,t in retired)
    stamp=time.strftime('%Y-%m-%d %H:%M',time.localtime())
    entry=O/'STATUS_ENTRY.md'
    text=stamp+""" **T1127 两个转向均有 TRAIN 邻居，来源族无交集。镜像初态通过，限位一致性失败，未发物理。** [报告](day_20261206/global_static_fixed_panel/T1127_MIRROR_REPORT.md) · [协议](day_20261206/global_static_fixed_panel/T1127_MIRROR_PROTOCOL.md) · [支持](../runs/t817_direction_control/t1127_mirror/RESULT.json) · [支持独审](../runs/t817_direction_control/t1127_mirror/INDEPENDENT.json) · [静态原件](../runs/t817_direction_control/t1127_mirror/STATIC.json) · [静态独审](../runs/t817_direction_control/t1127_mirror/STATIC_INDEPENDENT.json) · [限位定位](../runs/t817_direction_control/t1127_mirror/LIMIT.json) · [限位独审](../runs/t817_direction_control/t1127_mirror/LIMIT_INDEPENDENT.json) · [读回](../runs/t817_direction_control/t1127_mirror/LOCAL_READBACK.json) · [SHA-256](../runs/t817_direction_control/t1127_mirror/SHA256.txt)

固定驱动 0.76、转向 −0.90 / +0.90 的距离为 0.032690 / 0.018193，半径内各 1 / 2 族，全部 k=5。T1109 同族镜像共 64 卡、32 慢快对，静态几何、角色、时间和 1,536 束测距通过。裸模型前转向限位 ±0.45 rad，原生零帧执行器 ±0.5235987756 rad。已见 L 与 H 负转 22,400 步全部匹配原生控制目标，匹配裸模型裁切 0 步，右前轮实测绝对角最大 0.401794 rad。独审确认静态入口失败。无新增积分、拟合、Actor 更新或闭环收益证据，训练 NO-GO。下一候选为零积分追踪原生工厂装配前后限位、增益和限力，不改限位，不重做镜像几何，未登记。远端未核。

"""
    with entry.open('x') as w:w.write(text)
    files={p for p in O.iterdir() if p.is_file()}|set(D.glob('T1127_*'))|set(x.HERE.glob('t1127_*.py'))
    own=set(files)
    for plan in ('REGISTRATION','STATIC_PLAN','LIMIT_PLAN'):
        for k,h in get(plan)['pins'].items():
            g.check()
            p=x.ROOT/k
            assert p.is_file() and p.resolve().is_relative_to(x.ROOT) and x.sha(p)==h,k
            files.add(p)
    assert len([p for p in files if p.name=='ticks.jsonl.gz'])==64
    assert len([p for p in files if p.name=='decisions.jsonl'])==32
    links=[]
    listing=O/'SHA256.txt';receipt=O/'LOCAL_READBACK.json'
    for p in [entry,*D.glob('T1127_*.md')]:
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
    assert size+65536<16*2**20
    x.write(receipt,dict(status='PASS_LOCAL_READBACK',decision='NO-GO',support='PASS',static='FAIL_LIMIT_MISMATCH',limits='PASS_RECONSTRUCTION_ONLY',
        files=len(files),links=len(links),sha256_list=x.sha(listing),byte_budget=16*2**20,bytes_including_code_docs_status_before_receipt=size,
        report_sha=x.sha(D/'T1127_MIRROR_REPORT.md'),status_entry_sha=x.sha(entry),retired=sorted(retired),cpu_guard_samples=sum(r['samples'] for r in resources),
        waits=sum(r['waits'] for r in resources),min_free_GiB=min(r['minimum_available_GiB'] for r in resources),gpu=a['resources']['device'],
        gpu_remaining_compute_processes=len(compute),physics=0,static_forward_each=32,archived_steps_read_each=38400,old_control_steps_each=22400,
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
