"""Reconcile T902 with the six matched tasks. No simulator or policy execution."""
from collections import Counter
from pathlib import Path
import json
import t902_report as t

backup=t.fixed.RUNS/'t902_reconciliation'
out=t.OUT
doc=t.base.DOC/'T902_FACTOR_RESULTS.md'
suffix=[f'{i}_{v}' for i in (0,2,3) for v in ('source','scaled')]
modes='BDEC'
labels={'B':'原行程，无偏移','D':'仅行程减半','E':'仅向本车初始左侧平移 0.50 米','C':'行程减半并平移'}

def matched():
    t.base.window.small.checked_members(t.fixed.RUNS/'t901_ablation_report/LOCAL_READBACK.json')
    ref,bi,_=t.verify(t.mit)
    new,di,count=t.verify(t.fac)
    assert set(new)=={p+k for p in 'DE' for k in suffix}
    orig=t.read(t.mit.DESIGN)
    trial=t.read(t.fac.DESIGN)
    assert orig['policy']==trial['policy']
    cards={**orig['cards'],**trial['cards']}
    allrows={**ref,**new}
    rows={p+k:allrows[p+k] for p in modes for k in suffix}
    for k in suffix:
        for attr in ('pose','goal','limit'):
            assert all(cards[p+k][attr]==cards['B'+k][attr] for p in modes)
        for attr in ('radius_m','speed','moving_geom'):
            assert all(cards[p+k]['motion'][attr]==cards['B'+k]['motion'][attr] for p in modes)
    proof=t.read(t.fac.PROOF)['checks']
    for name,jobs in trial['blocks'].items():
        for j,job in enumerate(jobs):
            ready=t.read(t.base.BASE/name/f'READY_{8+j}.json')['resets'][str(j)]
            assert ready==proof[job['task']]==proof[job['task'].replace('_scaled','_source')]
    effects=t.factor(rows)
    summary={}
    for p in modes:
        group=[rows[p+k] for k in suffix]
        c=Counter(x['event'] for x in group)
        summary[p]={i:c[i] for i in t.LABEL}
        assert sum(summary[p].values())==6
        summary[p].update(steps=sum(x['steps'] for x in group),missing=0)
    for pair,e in effects.items():
        assert len(e['gain'])-len(e['loss'])==summary[pair[1]]['arrival']-summary[pair[0]]['arrival']
    total=sum(x['steps'] for x in new.values())
    assert total==sum(t.read(i.parent/'AUDIT.json')['physics'] for i in di)
    old=t.read(backup/'t902_factor_report_CHECKED_RESULTS.json.bak')
    assert old['rows']==new
    for k in suffix:
        for pair,e in effects.items():
            for field in ('gain','loss'):
                assert old['effects'][k][pair][field]==(k in e[field])
    passed={'half':all(effects[e]['support'] for e in ('BD','EC')),
            'offset':all(effects[e]['support'] for e in ('BE','DC'))}
    return dict(status='T902_MATCHED_RECONCILIATION',measured=12,reused=12,missing=0,
        physics=total,additional_physics=0,member_count=count,rows=rows,summary=summary,
        effects=effects,passed=passed,remote_readback=False),[*bi,*di]

def render(data):
    lines=['# T902　同一组六项的行程和偏移对照（更正）','',
        '原汇总把 T899 全集与 T902 子集混用，并将持续失败写成新增失败。这里严格配对 0 对穿、2 斜交、3 垂直交叉各两种速度。B、C 复用 T899，D、E 为仅有的新增实测。冻结策略、12 米本车路线、对车半径与对应速度均相同。每格 6 项。','',
        '|条件|到达|碰撞|超时|越界|缺测|物理步|','|---|---:|---:|---:|---:|---:|---:|']
    for p,v in data['summary'].items():
        lines.append(f"|{p} {labels[p]}|{v['arrival']}/6|{v['collision']}|{v['timeout']}|{v['boundary']}|{v['missing']}|{v['steps']:,}|")
    lines+=['','## 逐项到达翻转','','|比较|改变因素|新增到达|丢失到达|','|---|---|---|---|']
    for pair in ('BD','EC','BE','DC'):
        e=data['effects'][pair]
        factor='缩短行程' if pair in ('BD','EC') else '平移'
        lines.append(f"|{' → '.join(pair)}|{factor}|{'、'.join(e['gain']) or '无'}|{'、'.join(e['loss']) or '无'}|")
    assert all(data['passed'].values())
    lines+=['','两因素均满足预定的局部一致改善条件。缩短行程在两档偏移下各新增 3 项，平移在两档行程下各新增 1 项，四个比较均无丢失。D0_scaled 仍碰撞，E2_scaled 仍超时，E3_scaled 仍碰撞，均与 B 相同。不能由此判定存在协同效应。','',
        '对穿的两种速度下四组首包记忆均为零，却分别通过缩短行程或平移转为到达。斜交和垂直交叉缩短行程后，对车从首包开始可见，还改变了停车位置和时间。仅凭终局不能将收益归给记忆、时序或运动预测。每项一次，结论限于这三种几何及两档速度。','',
        '## 逐项核对','','原速 source 为预设对车速度，缩速 scaled 以 Stage 标称速度换算。中心距取初态及所有物理步的最小值，不能当作车身净空。达、撞、超分别表示到达、碰撞、超时。','',
        '|任务|对车速度（米/秒）|终局|首包记忆 c|首见（秒）|最近中心距（米）|','|---|---:|---|---:|---:|---:|']
    for k in suffix:
        for p in modes:
            v=data['rows'][p+k]
            lines.append(f"|{p+k}|{v['speed']:.2f}|{t.LABEL[v['event']]}|{v['c']:.4f}|{v['first_hit_s']:.1f}|{v['nearest_m']:.4f}|")
    r=t.R
    lines+=['',f"正式新增 {data['physics']:,} 步，{data['member_count']} 件批次原件本地读回。旧 JSON 的 physics 错填成员数，已按两份独审之和更正。第一轮零步渲染检查失败，恢复后 12 项通过。此次只复核存档，零新增物理步。远端未读回。",'',
        '[协议](T901_ABLATION_PROTOCOL.md) · [零步恢复](T902_ZERO_RECOVERY.md) · [记忆消融](T901_ABLATION_RESULTS.md)',
        ' · '.join(f'[{p} 独审]({r}/memory_weighted_fork/{n}/AUDIT.json)' for p,n in zip('DE',t.fac.NAMES)),
        f'[配对数据]({r}/t902_factor_report/CHECKED_RESULTS.json) · [本地读回]({r}/t902_factor_report/LOCAL_READBACK.json) · [旧版留档]({r}/t902_reconciliation/)']
    return '\n'.join(lines)+'\n'

def main():
    data,indexes=matched()
    content=render(data)
    result=out/'CHECKED_RESULTS.json'
    receipt=out/'LOCAL_READBACK.json'
    if t.read(result).get('status')=='T902_MATCHED_RECONCILIATION':
        assert data==t.read(result) and content==doc.read_text()
    else:
        for p in (result,receipt,doc):
            assert p.read_bytes()==(backup/(p.parent.name+'_'+p.name+'.bak')).read_bytes()
        t.base.write(result,data)
        doc.write_text(content)
        paths=[doc,result,Path(__file__).resolve(),Path(t.__file__),t.fac.DESIGN,t.a.DESIGN,t.mit.DESIGN,t.a.PROTOCOL,
               t.fac.PROOF,t.fac.FAILED/'STOP_RECORD.json',t.base.DOC/'T902_ZERO_RECOVERY.md',
               t.fixed.RUNS/'t901_ablation_report/LOCAL_READBACK.json',*indexes,*sorted(backup.iterdir())]
        rec=[dict(path=t.base.pin(f),bytes=f.stat().st_size,sha256=t.fixed.sha(f)) for f in paths]
        t.base.write(receipt,dict(state='LOCAL_SHA256_READBACK_PASS',members=rec,bytes=sum(x['bytes'] for x in rec),remote_readback=False))
    t.base.window.small.checked_members(receipt)
    print(data['summary'],data['effects'],data['physics'])
if __name__=='__main__':
    t.locked_report(main)
