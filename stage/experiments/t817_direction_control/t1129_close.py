"""Seal the T1129 paired sensor readout and publish a fail-closed status without editing prior evidence."""
import os,time,re,fcntl,subprocess,hashlib,traceback
from pathlib import Path
import t1091_r1_exporter as x
O=x.RUNS/'t1129_entry'
D=x.DOC
status=x.ROOT/'stage/docs/RESEARCH_STATUS.md'
def run(g):
    old=status.read_bytes()
    assert b'T1128 ' in old[:80] and b'T1129 ' not in old[:1000]
    assert not (O/'SHA256.txt').exists() and not list(O.glob('*FAIL*'))
    assert not subprocess.check_output(['systemctl','--user','list-units','stage*.service','--state=running','--no-legend'],text=True).strip()
    def get(name):return x.read(O/(name+'.json'))
    def sha(name):return x.sha(O/(name+'.json'))
    from PIL import Image
    from xml.etree import ElementTree
    reg,a,b,cap,fig=map(get,['REGISTRATION','RESULT','INDEPENDENT','CAPTURE','FIGURE'])
    assert reg['cap']['steps']==0 and reg['split']=='seen TRAIN only' and len(reg['families'])==8
    for start,field,result,plan in [('START','reg_sha',cap,'REGISTRATION'),('ANALYZE_START','plan_sha',a,'ANALYZE_PLAN'),
               ('AUDIT_START','plan_sha',b,'AUDIT_PLAN')]:
        row=get(start)
        assert row[field]==result[field]==sha(plan) and row['pid']==result['pid'] and row['ticks']==result['ticks']
        assert get(plan)['wall_ns']<=row['wall_ns']<=result['wall_ns']
    assert get('AUDIT_START')['result_sha']==b['result_sha']==sha('RESULT')
    assert a['reg_sha']==get('ANALYZE_PLAN')['reg_sha']==get('AUDIT_PLAN')['reg_sha']==sha('REGISTRATION')
    assert cap['status']=='COMPLETE_ZERO_ONLY' and cap['stream_sha']==x.sha(O/'NATIVE.jsonl')
    assert len((O/'NATIVE.jsonl').read_text().splitlines())==len(reg['cards'])==cap['cards']==b['static']==64
    assert len(reg['frames'])==b['matching_originals']==len(a['mirror'])==len(a['slow_fast'])==32
    assert all(a['slow_fast'].values()) and all(a['checks'].values()) and all(a['diagnostics'].values())
    assert a['status']==b['entry']=='PASS' and b['status']=='PASS_INDEPENDENT_RECONSTRUCTION' and b['observability']=='PASS_SEEN_ONLY'
    assert cap['commands']==b['commands']==128 and cap['geometry']==b['geometry']==8320 and b['model_fields']==54
    assert 671.71331<=b['min_bound_mm']<671.71332 and round(min(r['min_mm'] for r in a['native'].values()),5)==671.71375
    assert b['max_command']==0 and b['max_clock']<8.89e-16
    assert b['max_packet']<1.02e-7 and b['max_reflection']<1.20e-7 and b['max_old_packet']<1.16e-7
    z=a['analytic']
    assert z['array_sha']==x.sha(O/'RAYS.npz') and z['rays']==b['rays']==39936 and z['scans']==832
    assert z['static_bad']==z['motion_bad']==b['role_mismatches']==0 and max(z['static_max'],z['motion_max'])<1.35e-13
    assert b['max_ray_vs_gpu_or_cpu']<1.33e-13 and a['resources']['peak_bytes']==8186880
    assert a['old_rows']==b['old_rows']==224 and a['by_k']==b['by_k'] and len(a['pairs'])==16
    cols=['both','either','input_diff','last6','query','same_applied']
    assert fig['plan_sha']==sha('FIGURE_PLAN') and fig['variables']==cols[:-1]+['n - same_applied']
    matrix=[]
    for k in range(7):
        z=a['by_k'][str(k)]
        assert z['same_previous']==z['same_vehicle']==z['n']==16 and z['non_lidar']==z['unexplained']==0
        assert z['four_any']==z['either'] and z['prefix']==z['last6'] and z['input_diff']==z['raw48']
        matrix.append([z[j] for j in cols[:-1]]+[16-z['same_applied']])
    assert matrix==fig['matrix_by_time']==[[16,16,0,0,0,0]]+[[16,16,16,16,16,0]]*3+[[4,8,8,16,16,0],[0,0,0,16,16,0],[0,0,0,16,16,16]]
    assert all(p['first']==p['first_query']==1 for p in a['pairs'].values())
    ident={(n,k) for n,k in b['same_actor_input_59']}
    assert ident=={(n,j) for n,p in a['pairs'].items() for j,row in enumerate(p['rows']) if not row['input_diff']}
    for k,lo,hi in [(1,4.79e-6,1.22e-5),(6,8.34e-7,9.61e-4)]:
        v=[p['rows'][k]['query'] for p in a['pairs'].values()]
        assert min(v)>=lo and max(v)<=hi
    sides={'+y':[],'-y':[]}
    for n,p in a['pairs'].items():
        side='+y' if reg['cards'][n+'-V0_O']['velocity'][1][1]>0 else '-y'
        sides[side].append(n)
        assert ((n,4) in ident)==(side=='-y')
        fam=n.split('-')[1]
        assert p['rows'][4]['rear']==([1,1] if fam in ('F0003','F0005') else [1,0] if fam in ('F0010','F0012') else [0,0])
    assert len(sides['+y'])==len(sides['-y'])==8
    assert {v.split('-')[1] for v in sides['-y']}=={'F0004','F0006','F0011','F0013'}
    assert fig['png']==x.sha(O/'visibility.png') and fig['svg']==x.sha(O/'visibility.svg')
    assert ElementTree.parse(O/'visibility.svg').getroot().tag.endswith('svg')
    with Image.open(O/'visibility.png') as im:
        assert list(im.size)==fig['size']
        im.verify()
    retired=set();resources=[]
    for p in O.glob('*.json'):
        rec=x.read(p)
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
    assert len(retired)==len(resources)==7
    compute=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).split()
    assert all(str(pid) not in compute for pid,t in retired)
    stamp=time.strftime('%Y-%m-%d %H:%M',time.localtime())
    entry=O/'STATUS_ENTRY.md'
    text=stamp+""" **T1129 同装配镜像入口独审通过。已见 TRAIN 16 对在 0.2 s 均可区分，1.0–1.2 s 当前输入均相同，历史仍不同。** [报告](day_20261206/global_static_fixed_panel/T1129_ENTRY_REPORT.md) · [图](../runs/t817_direction_control/t1129_entry/visibility.png) · [事前协议](day_20261206/global_static_fixed_panel/T1129_ENTRY_PROTOCOL.md) · [逐卡原件](../runs/t817_direction_control/t1129_entry/NATIVE.jsonl) · [读出](../runs/t817_direction_control/t1129_entry/RESULT.json) · [独审](../runs/t817_direction_control/t1129_entry/INDEPENDENT.json) · [读回](../runs/t817_direction_control/t1129_entry/LOCAL_READBACK.json) · [SHA-256](../runs/t817_direction_control/t1129_entry/SHA256.txt)

T1109 原卡 32 加同族反射 32，仍为 8 个已见族。64 份装配指纹与 54 项配置、8,320 对静态几何、128 组命令通过，39,936 束身份差 0。动态只读原卡 B0 的 224 行。0.8 s 仅 8/16 对当前输入不同，事后分层全部沿 +y，方向与族混杂。1.2 s 交回控制时，16 对历史和冻结查询仍不同，最大动作分量差 0.000961。不能推出避碰收益。下一候选为分卡固定驱动、反向转向的原卡与镜像物理对照，同卡比前 100 步、历史和查询，沿用原卡自然基线与负转，镜像另测自然基线，未登记。T1127 与 T1128 失败保留。无新增积分、策略调用、辅助拟合或 Actor 更新，闭环收益未测，训练 NO-GO。远端未核。

"""
    with entry.open('x') as w:w.write(text)
    files={p for p in O.rglob('*') if p.is_file()}|set(D.glob('T1129_*'))|set(x.HERE.glob('t1129_*.py'))
    own=set(files)
    for plan in ('REGISTRATION','ANALYZE_PLAN','AUDIT_PLAN','FIGURE_PLAN'):
        for k,h in get(plan)['pins'].items():
            g.check()
            p=x.ROOT/k
            assert p.is_file() and p.resolve().is_relative_to(x.ROOT) and x.sha(p)==h,k
            files.add(p)
    links=[]
    listing=O/'SHA256.txt';receipt=O/'LOCAL_READBACK.json'
    for p in [entry,*D.glob('T1129_*.md')]:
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
    assert len([p for p in files if p.name=='decisions.jsonl'])==32
    assert size+65536<reg['cap']['bytes']==32*2**20
    x.write(receipt,dict(status='PASS_LOCAL_READBACK',decision='NO-GO',entry=b['entry'],audit=b['status'],observability=b['observability'],
        files=len(files),links=len(links),sha256_list=x.sha(listing),byte_budget=reg['cap']['bytes'],bytes_including_code_docs_status_before_receipt=size,
        report_sha=x.sha(D/'T1129_ENTRY_REPORT.md'),status_entry_sha=x.sha(entry),retired=sorted(retired),cpu_guard_samples=sum(r['samples'] for r in resources),
        waits=sum(r['waits'] for r in resources),min_free_GiB=min(r['minimum_available_GiB'] for r in resources),gpu=a['resources']['device'],
        gpu_peak_bytes=a['resources']['peak_bytes'],gpu_remaining_compute_processes=len(compute),physics=0,policy_calls=0,
        assembly=64,static_audit=64,geometry_each=8320,commands_each=128,rays_each=39936,old_rows_each=224,old_pairs=16,seen_families=8,
        current_different=[z[2] for z in matrix],recent_history_different=[z[3] for z in matrix],posthoc_k4_by_side=sides,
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
