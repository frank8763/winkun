"""Tables and provenance for the registered four arms, generated from the audited data."""
import json
from pathlib import Path
R=Path(__file__).resolve().parents[2]/'runs/t817_direction_control'
NAMES=['A　冻结策略','B　仅任务回报','C　实测代价','D　约束风险项的平均偏移']
ARMS=['frozen','reward','measured','centered']
def counts(d):
    rows=['|策略|安全到达|到达|前撞|后撞|停车接触|超时|越界|缺测|物理步|',
          '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for arm,label in zip(ARMS,NAMES):
        m=d['metrics'][arm]
        assert m['n']==32 and m['front']+m['rear']+m['arrival']+m['timeout']+m['boundary']==32
        data=[f"{m[k]}/32（{m[k]/32:.1%}）" for k in ['clear','arrival']]
        data.extend(str(m[k]) for k in ('front','rear','stopped','timeout','boundary'))
        rows.append('|'+ '|'.join([label,*data,'0',f"{m['steps']:,}"])+'|')
    return '\n'.join(rows)

def paired(d):
    lines=['|D 相对各组|原成功保留|新增|丢失|净增|配对差 95% 区间（百分点）|','|---|---:|---:|---:|---:|---:|']
    for name,label in zip(ARMS[:-1],'ABC'):
        for k,title in [('clear','安全到达'),('goal','到达')]:
            v=d['pairs'][name][k]
            a,b=v['ci_pp']
            assert v['retained']+len(v['new'])==d['metrics']['centered']['clear' if k=='clear' else 'arrival']
            lines.append(f"|{label} 的{title}|{v['retained']}/{v['retained']+len(v['lost'])}|{len(v['new'])}|{len(v['lost'])}|{v['net']:+d}|[{a:+.3f}, {b:+.3f}]|")
    return '\n'.join(lines)

def side(d):
    lines=['|策略|前紧到达|前紧安全到达|后紧到达|后紧安全到达|','|---|---:|---:|---:|---:|']
    for arm,label in zip(ARMS,NAMES):
        v=d['sides'][arm]
        cells=[str(v[t][field])+'/16' for t in ['front','rear'] for field in ['arrival','clear']]
        lines.append('|'+label+'|'+'|'.join(cells)+'|')
    return '\n'.join(lines)

def cases(d):
    lines=['|起点|A|B|C|D|','|---|---:|---:|---:|---:|']
    for k,r in d['rows'].items():
        if len({v['code'] for v in r['arms'].values()})==1:continue
        cells=[]
        for arm in ARMS:
            v=r['arms'][arm]
            path=v['source']
            assert path.startswith('stage/runs/')
            cells.append(f"[{v['code']} · {v['minimum_cm']:.3f}](../../../{path.removeprefix('stage/')}/trace.npz)")
        lines.append('|'+k+'|'+'|'.join(cells)+'|')
    if len(lines)==2:return '32 个起点的四组终局类别逐一相同。'
    return '\n'.join(lines)
if __name__=='__main__':
    d=json.loads((R/'t982_report/DETAIL.json').read_text())
    d.update(json.loads((R/'t982_local/audit/RESULT.json').read_text())['analysis'])
    for fn in [counts,paired,side,cases]:print(fn(d),'\n')
