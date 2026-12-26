"""Reconstruct T903 outcomes and trajectory equivalence from closed, hashed archives."""
from pathlib import Path
from collections import Counter
from unittest.mock import patch
import sys,os,fcntl,subprocess
import numpy as np
import t903_loader as loader
from t903_loader import t,s,fixed,base,read,leases
from t901_ablation import memory
import t898_summary as previous
OUT=fixed.RUNS/'t903_side_report'
DOC=base.DOC/'T903_SIDE_RESULTS.md'
R='../../../runs/t817_direction_control'
arms=('parent','initial','live','left','right')
labels=dict(parent='T893 无新增读出',initial='T895 首包',live='逐包重算',left='固定向左',right='固定向右')
envs={'static':'静态','dynamic':'动态'}
events={'arrival':'到达','collision':'碰撞','timeout':'超时','boundary':'越界'}

def measure(path,event,steps):
    data=np.fromfile(path.with_name('physics.f64'),dtype='<f8').reshape(-1,9)
    assert len(data)==steps<=83766 and np.isfinite(data).all() and not data[:-1,3:7].any()
    with np.load(path) as z:
        distance=np.linalg.norm(data[:,:2]-z['goal'],axis=1)
        assert (distance[:-1]>.2).all()
        assert bool(data[-1,3])==bool(z['contacts'].size)
        assert bool(data[-1,6])==bool((np.abs(data[:,:2])>7.5).any())
        final='boundary' if data[-1,6] else 'collision' if data[-1,3] else 'arrival' if distance[-1]<=.2 else 'timeout'
        assert final==event and (final!='timeout' or steps==83766)
        return dict(outcome=event,steps=steps,contacts=z['contacts'].tolist(),first=float(z['actions'][0,1]),
                    hits=int(z['hits'].any(1).sum()) if len(z['hits']) else 0,trace=base.pin(path),
                    **memory(z['states'][0]))

def compare(x,y):
    p,q=[fixed.ROOT/v['trace'] for v in (x,y)]
    with np.load(p) as u,np.load(q) as v:
        for k in ('initial','scene','goal'):assert np.array_equal(u[k],v[k])
        assert np.array_equal(u['states'][0],v['states'][0])
        eq={k:u[k].shape==v[k].shape and u[k].dtype==v[k].dtype and u[k].tobytes()==v[k].tobytes() for k in u.files}
        n=min(len(u['actions']),len(v['actions']))
        idx=np.flatnonzero((u['actions'][:n]!=v['actions'][:n]).any(1))
    paths=[f.with_name('physics.f64') for f in (p,q)]
    phys=fixed.sha(paths[0])==fixed.sha(paths[1])
    l,r=[np.fromfile(f,dtype='<f8').reshape(-1,9) for f in paths]
    n=min(len(l),len(r))
    assert np.array_equal(l[:n,7:],r[:n,7:])
    return dict(identical=bool(all(eq.values()) and phys),physics_equal=phys,
                fields_not_equal=[k for k,val in eq.items() if not val],
                first_action_step=int(idx[0]*100) if idx.size else None,
                max_separation_m=float(np.linalg.norm(l[:n,:2]-r[:n,:2],axis=1).max()))

def collect():
    files=[Path(__file__).resolve(),loader.DESIGN,loader.PROTOCOL,loader.OLD,loader.ENTRY,t.ENTRY,t.PROTOCOL,
           loader.original()/'LOCAL_READBACK.json',Path(previous.__file__),Path(__file__).with_name('t901_ablation.py')]
    d=read(loader.DESIGN)
    leases.verify_inputs(d)
    table={env:[{} for i in range(8)] for env in envs}
    for label,folder in [('parent',s.REPORT),('initial',s.OUT)]:
        old,_,indexes=previous.panel(folder)
        files.extend([folder/'CHECKED_RESULTS.json',folder/'LOCAL_READBACK.json',*indexes])
        for env in envs:
            for i in range(8):
                v=old['table'][t.task(i)][env]['new']
                table[env][i][label]=measure(fixed.ROOT/v['trace'],v['outcome'],v['steps'])
    total=count=0
    with patch.object(t,'DESIGN',loader.DESIGN):
        for i,n in enumerate(loader.NAMES):
            a=t.check(n)
            folder=base.BASE/n
            idx=folder/'LOCAL_READBACK.json'
            files.append(idx)
            count+=len(read(idx)['members'])
            total+=a['physics']
            for j,row in enumerate(a['rows']):
                env,arm=row['environment'],row['arm']
                assert row['task']==t.task(i) and arm not in table[env][i]
                item=measure(folder/f'roll_{j}/ep_00/trace.npz',row['outcome'],row['steps'])
                assert item['hits']==row['moving_hit_packets'] and item['contacts']==row['contacts']
                table[env][i][arm]=item
    assert total==sum(z[k]['steps'] for rows in table.values() for z in rows for k in t.ARMS)<=4020768
    summary={};paired={};traces={}
    for env,rows in table.items():
        summary[env]={};paired[env]={};traces[env]={}
        for arm in arms:
            c=Counter(row[arm]['outcome'] for row in rows)
            assert sum(c.values())==8 and set(c)<=events.keys()
            summary[env][arm]={k:c[k] for k in events}
            if arm=='initial':continue
            gain=[];loss=[]
            for i,row in enumerate(rows):
                x,y=row[arm]['outcome'],row['initial']['outcome']
                if x!=y and x=='arrival':loss.append(i)
                if x!=y and y=='arrival':gain.append(i)
            paired[env][arm]=dict(gain=gain,loss=loss)
            traces[env][arm]=[compare(row['initial'],row[arm]) for row in rows]
    passed={arm:all(not paired[e][arm]['loss'] and summary[e]['initial']['collision']<=summary[e][arm]['collision']
                 and not summary[e]['initial']['boundary'] and not summary[e][arm]['boundary'] for e in envs)
                 and any(paired[e][arm]['gain'] for e in envs) for arm in ('parent',*t.ARMS)}
    return dict(table=table,summary=summary,paired=paired,passed=passed,traces=traces,physics=total,files=count,
                measured=48,reference=32,missing=0,remote_readback=False),files

def render(d):
    rows=['# T903　长距选侧机制对照','',
        '同一张 T502 开发图。每臂 12.565 米八个扇区，静动分列。T893、T895 复用已审轨迹。其余三臂只替换选侧系数。未重新训练或改变到达阈值。','',
        '|读出|环境|到达|碰撞|超时|越界|缺测|与首包完全同轨|','|---|---|---:|---:|---:|---:|---:|---:|']
    for arm in arms:
        for e,title in envs.items():
            c=d['summary'][e][arm]
            n='—' if arm=='initial' else f"{sum(x['identical'] for x in d['traces'][e][arm])}/8"
            rows.append(f"|{labels[arm]}|{title}|{c['arrival']}/8|{c['collision']}|{c['timeout']}|{c['boundary']}|0|{n}|")
    rows+=['','同轨要求全部归档数组的形状、类型和字节，以及逐物理步记录的 SHA-256 完全一致。下表以 T895 为目标臂，新增和丢失列扇区编号。','',
           '|对照|静态新增|静态丢失|动态新增|动态丢失|达到预定配对优势|','|---|---|---|---|---|---|']
    for arm,passed in d['passed'].items():
        cells=['、'.join(map(str,d['paired'][e][arm][f])) or '无' for e in envs for f in ('gain','loss')]
        rows.append('|'+ '|'.join([labels[arm],*cells,'是' if passed else '否'])+'|')
    rows+=['','## 逐项终局','','每格按静态／动态排列。首包系数与首包权重从已存观测独立复算，固定方向只更换该系数。','',
        '|扇区|首包 c|首包权重|T893|T895|逐包|固定左|固定右|','|---|---:|---:|---|---|---|---|---|']
    for i in range(8):
        v=d['table']['static'][i]['initial']
        assert v['c']==d['table']['dynamic'][i]['initial']['c']
        cells=['／'.join(events[d['table'][e][i][a]['outcome']] for e in envs) for a in arms]
        rows.append(f"|{i}|{v['c']:.4f}|{v['alpha']:.4f}|"+'|'.join(cells)+'|')
    rows+=['','## 证据边界','']
    if all(v['identical'] for e in envs for v in d['traces'][e]['right']):
        rows+=['**固定向右完整复现了首包策略。** 所有长距起点的左右空间差都饱和为 −1。固定向右与 T895 在这张图上的全部长距动作和轨迹均相同。此前的到达提升仍成立，但不能由这批任务区分自适应选侧和固定偏向。','']
    rows+=['扇区 7 原起点静动在 3.132 秒撞墙，初始近障使新增权重为零。既有 −0.30° 复验也未救回。短中距 32 项核对初始门为零及 T893、T895 轨迹一致，其余对照仅有代数等价，不另行计入实跑。','',
      f"新增 48 项、{d['physics']:,} 步，八批独审及 {d['files']} 件本地原件读回。首次加载因身份文件配错停止，零尝试、零物理，恢复前核对了 24 个存档首包。远端未读回。",'',
      f"[协议](T903_SIDE_PROTOCOL.md) · [加载恢复](T903_LOADER_RECOVERY.md) · [原图结果](T895_T898_SUMMARY.md) · [逐项及差异]({R}/t903_side_report/CHECKED_RESULTS.json) · [本地读回]({R}/t903_side_report/LOCAL_READBACK.json)",'',
      ' · '.join(f'[{i} 独审]({R}/memory_weighted_fork/{n}/AUDIT.json)' for i,n in enumerate(loader.NAMES))]
    return '\n'.join(rows)+'\n'

def main():
    with (fixed.RUNS/'.stage_writer.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert os.sched_getaffinity(0)<=leases.resource_sample()[0]
        assert not subprocess.check_output(['systemctl','--user','list-units','--no-legend','--state=active,activating,deactivating','stage-t903-*'],text=True).strip()
        data,files=collect()
        body=render(data)
        res=OUT/'CHECKED_RESULTS.json'
        idx=OUT/'LOCAL_READBACK.json'
        if not OUT.exists():
            assert not DOC.exists()
            OUT.mkdir()
            base.dump(res,data)
            with DOC.open('x') as w:w.write(body)
            rec=[dict(path=base.pin(f),bytes=f.stat().st_size,sha256=fixed.sha(f)) for f in dict.fromkeys([DOC,res,*files])]
            base.dump(idx,dict(state='LOCAL_SHA256_READBACK_PASS',members=rec,bytes=sum(m['bytes'] for m in rec),remote_readback=False))
        assert data==read(res) and DOC.read_text()==body
        base.window.small.checked_members(idx)
        print(data['physics'],data['passed'],data['summary'])
if __name__=='__main__':main()
