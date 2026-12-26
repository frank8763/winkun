"""Report-only cross-tabulation. No gate, action selection, simulator or fitting."""
import math

EPS = 1e-12
SPEED_EPS = 1e-10


def breakdown(samples, forecasts, audits, speeds, physical):
    """Intersect the two audited direction groups with the frozen controller outcome."""
    assert len(samples) == len(speeds) == 192
    names = ('state', 'history')
    assert all(len(forecasts[x]) == 192 and all(map(math.isfinite, forecasts[x])) for x in names)
    by_key = {(r['key'],r['arm']): r for r in physical}
    assert len(by_key) == len(physical) == 576
    safe = {a:set() for a in ('center','drive_a','drive_b')}
    for (key,arm),row in by_key.items():
        if row['outcome']=='arrival' and min(row['gap'])>=.05:
            safe[arm].add(key)
    c,lo,hi = (safe[a] for a in ('center','drive_a','drive_b'))
    keys={f'L{i:02d}' for i in range(192)}
    assert set(by_key) == {(k,a) for k in keys for a in safe}
    for i,(r,s) in enumerate(zip(samples,speeds,strict=True)):
        k=f'L{i:02d}'
        assert r['key']==k==s['key'] and r['family']==s['layout']==i//4
        assert r['center']==s['center_safe']==(k in c)
        assert r['safe']==[k in lo,k in hi]
        assert s['low_only']==(k in lo-hi) and s['high_only']==(k in hi-lo)
        assert abs(s['prediction']-forecasts['history'][i])<=EPS
    groups=[]
    for side, sign, safe_keys in [('low',-1,lo-hi),('high',1,hi-lo)]:
        for center in (False,True):
            ids=[i for i,r in enumerate(samples) if r['center']==center and
                 r['safe']==[side=='low',side=='high']]
            subset=(safe_keys & c) if center else (safe_keys - c)
            assert {samples[i]['key'] for i in ids}==subset
            hits={}; ties={}; opposite={}
            for name in names:
                v=forecasts[name]
                hits[name]={i for i in ids if sign*v[i]>EPS}
                ties[name]={i for i in ids if abs(v[i])<=EPS}
                opposite[name]={i for i in ids if sign*v[i]<-EPS}
                check=audits[name]['flip_'+side]
                assert {f'L{i:02d}' for i in check['ids']}==safe_keys
                assert hits[name]==set(ids).intersection(check['hits'])
                assert len(ids)==len(hits[name])+len(ties[name])+len(opposite[name])
            b,h=hits['state'],hits['history']
            wrong=opposite['history']
            complete=[i for i in wrong if speeds[i]['full']]
            verified=[]
            for i in complete:
                r=speeds[i]
                down=r['low']<r['before']-SPEED_EPS
                up=r['high']>r['before']+SPEED_EPS
                assert down==r['down'] and up==r['up']
                if down and up:verified.append(i)
            groups.append(dict(side=side,center=center,n=len(ids),layouts=len({i//4 for i in ids}),
                   baseline=len(b),candidate=len(h),retained=len(b&h),gained=len(h-b),lost=len(b-h),
                   opposite=len(wrong),ties=len(ties['history']),full=len(complete),
                   verified=len(verified),wrong_ids=[samples[i]['key'] for i in sorted(wrong)]))
    assert sum(g['n'] for g in groups)==len(lo^hi)
    return groups, len(c-(lo|hi)), len(keys-(lo|hi|c)), len(lo&hi)


def render(samples, prediction, audit, speed, score):
    forecasts={n:prediction['prediction'][prediction['arms'].index(n)] for n in ('state','history')}
    groups,center_only,none,both=breakdown(samples,forecasts,audit['safety'],speed['items'],score['rows'])
    st=speed['stats']
    for key,ref in [('n','low_only'),('opposite','prefer_high'),('ties','ties'),
                    ('full','covered'),('verified','both'),('candidate','correct')]:
        assert sum(g[key] for g in groups[:2])==st[ref]
    assert groups[1]['opposite']==st['center_safe']
    body=['## 原控制也能安全到达吗？','',
          '这是对既有折外判断的补充统计，不改变任何门槛。三种动作共用同一前缀。原控制按冻结策略执行，车速可以变化。下表仅列两种干预中恰有一种安全到达的起点。','',
          '|唯一安全的干预|原控制安全|起点数（布局数）|基线判对|变化率判对|共同判对|新增判对|丢失|反向误判|平局|',
          '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for g in groups:
        body.append('|%s|%s|%d（%d）|%d|%d|%d|%d|%d|%d|%d|' % (
            '减小驱动' if g['side']=='low' else '增大驱动','是' if g['center'] else '否',
            *(g[k] for k in ('n','layouts','baseline','candidate','retained','gained','lost','opposite','ties'))))
    g=groups[0]
    body+=['',f"在三种动作中只有减小驱动安全的 {g['n']} 个起点，变化率模型误判增大驱动 {g['opposite']} 次，平局 {g['ties']} 次。"
           f"其中误判有 {g['full']} 个具备完整速率窗口，{g['verified']} 个同时实测到小驱动后减速、大驱动后加速。"
           f"反向误判编号为 {'、'.join(g['wrong_ids']) or '无'}。",'',
           f'另有 {center_only} 个起点仅原控制安全，{none} 个三种动作均未达安全要求，{both} 个两种干预均安全。'
           '方向判断没有覆盖所有可用动作，也不能当作控制器实际挽回的成功次数。各行布局可能重复。','']
    return body
