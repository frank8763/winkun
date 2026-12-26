"""Offline paired description of existing T952 records. No actor, training or simulator calls."""
from pathlib import Path
import fcntl
import math
from statistics import median
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from t954_failure_recount import RUN, DOC, guard, check_files, read, load
from t905_panel import receipt, write, check_receipt
import t952_policy as policy

BASE = RUN / 't952_trial'
OUT = RUN / 't952_clearance_pairs'
HERE = Path(__file__).resolve()
ARMS = ('T950', 'T952')


def recount():
    assert read(BASE / 'LOCAL_READBACK.json')['state'] == 'LOCAL_SHA256_READBACK_PASS'
    n = check_files(BASE)
    audit, scores = (read(BASE / role / 'RESULT.json') for role in ('audit', 'score'))
    assert audit['state'] == 'AUDIT_PASS' and not audit['missing']
    indexed = {(s['key'], s['arm']): s for s in read(BASE / 'test/RESULT.json')}
    pairs = {v['key']: v for v in scores['pairs']}
    assert len(pairs) == 24 and len(indexed) == 120
    cases, summaries = {}, []
    for f in sorted((BASE / 'test').glob('slot*/*/DONE.json')):
        meta = read(f)
        if meta['arm'] not in ARMS:
            continue
        guard()
        a, z, s = load(f.parent, 17)
        key = s['key'], s['arm']
        assert key not in cases and indexed[key] == s
        g = np.load(f.with_name('geometry.npy'), mmap_mode='r', allow_pickle=False)
        assert g.shape == (len(a) + 1, 30) and np.array_equal(g[1:, :2], a[:, :2])
        assert g[:, 20:23].min() == s['min_gap'] and len(a) > 4000
        assert s['stopped_hit'] == bool(a[-1, 3] and math.dist(a[-1, :2], a[-501, :2]) < .025)
        assert s['seconds'] == s['steps'] * .002
        cases[key] = (g, z, s)
    assert len(cases) == 48
    for key, expected in sorted(pairs.items()):
        first = expected['first_change']
        (a, za, sa), (b, zb, sb) = (cases[key, arm] for arm in ARMS)
        limit = min(len(za['actions']), len(zb['actions']))
        assert first == np.flatnonzero(np.any(za['actions'][:limit] != zb['actions'][:limit], axis=1))[0]
        assert np.array_equal(za['states'][:first+1], zb['states'][:first+1])
        assert np.array_equal(a[:100*first+1], b[:100*first+1])
        assert first < 40
        # Exclude the separate, latched close-wall start rule on this panel.
        assert 6 * float(za['states'][0, 8:40].min()) >= math.hypot(.43, .395000001)
        for arm, prefix in zip(ARMS, ('before', 'after')):
            g, z, s = cases[key, arm]
            gb, zbase, _ = cases[key[0] + 'B', arm]
            assert s['min_gap'] == expected[prefix + '_gap'] and s['outcome'] == expected[prefix]
            assert np.array_equal(g[:4001], gb[:4001])
            for field in ('states', 'actions'):
                assert np.array_equal(z[field][:41], zbase[field][:41])
        row = dict(key=key, first_command_difference_s=first/5)
        for arm, (g, _, s) in zip(ARMS, (cases[key, x] for x in ARMS)):
            row[arm] = dict(outcome=s['outcome'], seconds=s['seconds'], stopped_hit=s['stopped_hit'],
                            contacts=s['contacts'], min_cm=s['min_gap']*100,
                            forward_at_8s_cm=float(100*(g[4000, 0]-g[0, 0])),
                            gap0_at_8s_cm=float(100*g[4000, 20]), gap1_at_8s_cm=float(100*g[4000, 21]))
        summaries.append(row)

    def delta(row, field):
        return row['T952'][field]-row['T950'][field]

    roots = [x for x in summaries if x['key'].endswith('B')]
    turns = [x for x in summaries if x['key'].endswith('D')]
    gained = [x for x in summaries if x['T950']['outcome'] == 'collision']
    kept = [x for x in summaries if x['T950']['outcome'] == 'arrival']
    assert all(x['T952']['outcome'] == 'arrival' for x in summaries)
    assert [x['key'] for x in gained] == audit['gained'] and not audit['lost']
    assert all(x['T950']['contacts'] == ['real_circle_obs_1'] for x in gained)
    assert all(delta(x, 'forward_at_8s_cm') > 0 and delta(x, 'gap0_at_8s_cm') < 0
               and delta(x, 'gap1_at_8s_cm') > 0 for x in roots)
    assert all(delta(x, 'min_cm') < 0 for x in turns)
    stats = dict(verified_source_files=n, clock_hz=500, first_difference_s=[min(x['first_command_difference_s'] for x in roots),
                 max(x['first_command_difference_s'] for x in roots)],
                 gained_cases=len(gained), gained_origins=len({x['key'][0] for x in gained}),
                 gained_stopped=sum(x['T950']['stopped_hit'] for x in gained),
                 median_paired_at_8s_cm={field: median(delta(x, field) for x in roots)
                    for field in ('forward_at_8s_cm', 'gap0_at_8s_cm', 'gap1_at_8s_cm')},
                 reversal_group_medians_cm={arm:median(x[arm]['min_cm'] for x in turns) for arm in ARMS},
                 reversal_median_delta_cm=median(delta(x, 'min_cm') for x in turns),
                 common_arrivals=len(kept), slower=sum(delta(x, 'seconds')>0 for x in kept),
                 common_median_time_delta_s=median(delta(x, 'seconds') for x in kept))
    return cases, dict(analysis='post_hoc_descriptive', stats=stats, rows=summaries)


def triggers(cases, result):
    """Replay only the causal tracker up to first divergence. No policy network call."""
    records = []
    for pair in result['rows']:
        guard()
        key = pair['key']
        _, base, _ = cases[key, 'T950']
        _, revised, _ = cases[key, 'T952']
        j = round(pair['first_command_difference_s']*5)
        mem = policy.tr.Memory()
        for i, packet in enumerate(revised['states'][:j+1]):
            mem.read(packet)
            weight, side = policy.pair(mem, packet)
            assert weight == int(i == j)
        assert len(mem.tracks)==2 and all(q.k == j for q in mem.tracks)
        records.append(dict(key=key, first_packet=j, weight=float(weight), side=float(side),
                            hits=[int(q.hits) for q in mem.tracks],
                            widths=[int(q.width) for q in mem.tracks],
                            age_packets=[int(j-q.k) for q in mem.tracks],
                            command_before=base['actions'][j].tolist(),
                            command_after=revised['actions'][j].tolist()))
    return records


def chart(cases):
    """Use the recorded minimum across three pedestrians. Curves terminate at contact."""
    sc = 2
    im = Image.new('RGB', (1460*sc, 784*sc), '#ffffff')
    pen = ImageDraw.Draw(im)
    ink, gray, old, new = '#142e42', '#526779', '#a74522', '#007767'
    fonts = {}
    def label(x, y, msg, size=22, color=ink, anchor='lm', bold=False):
        face = 'Bold' if bold else 'Regular'
        if (face, size) not in fonts:
            fonts[face, size] = ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-'+face+'.ttc', size*sc, index=2)
        pen.text((x*sc,y*sc),msg,fill=color,font=fonts[face,size],anchor=anchor)
    def line(pts, color, width=1):
        pen.line([(round(x*sc),round(y*sc)) for x,y in pts],fill=color,width=width*sc,joint='curve')
    def dot(x,y,col):
        pen.ellipse(((x-6)*sc,(y-6)*sc,(x+6)*sc,(y+6)*sc),fill=col,outline='white',width=2*sc)
    label(48,52,'同一起点，行人第 8 秒之后的走向改变了结果',36,bold=True)
    label(48,108,'三人留出场  ·  起点 4  ·  车身到最近行人的采样净空（厘米）',22,gray)
    for x, col, name in [(920,old,'T950  原策略'), (1150,new,'T952  改进策略')]:
        line([(x,104),(x+43,104)], col, 5)
        label(x+56,104,name,21,col,bold=True)
    for left, key, heading in [(90,'4B','B    行人保持速度横穿'), (802,'4D','D    行人中途折返')]:
        label(left,179,heading,26,bold=True)
        def xx(sec):return left+(sec-5)*74
        def yy(gap):return 550-gap*3.1
        pen.rectangle((left*sc,240*sc,xx(8)*sc,550*sc),fill='#f0f5f9')
        for val in [0,25,50,75,100]:
            y=yy(val)
            line([(left,y),(xx(13),y)], '#d6e0e7', 1)
            label(left-12,y,str(val),18,gray,'rm')
        label(xx(6.5),260,'行人走向相同',17,gray,'mm')
        for sec in range(5,14):
            x=xx(sec)
            if sec==8:line([(x,240),(x,550)],'#8499aa',2)
            label(x,576,str(sec),19,gray,'mm')
        label(xx(13),606,'时间（秒）',17,gray,'rm')
        for arm,col in zip(ARMS, (old,new)):
            g,_,s=cases[key,arm]
            samples=g[:,20:23].min(axis=1)*100
            end=min(len(samples)-1,6500)
            idx=list(range(2500,end,5))+[end]
            line([(xx(i/500),yy(samples[i])) for i in idx],col,4)
            j=int(samples.argmin())
            assert 2500<=j<=end
            dot(xx(j/500),yy(samples[j]),col)
            if s['outcome']=='collision':
                label(xx(j/500)+13,528,f'{j/500:.3f} 秒碰撞',19,old,bold=True)
            else:
                offset = -95 if arm=='T950' else 31
                label(xx(j/500)+offset,yy(samples[j])+(34 if arm=='T950' else -39),f'{samples[j]:.2f} cm',20,col,bold=True)
        label(left,651,('T950 停车后被撞，T952 到达' if key=='4B' else '两组都到达，T952 的最小净空更小'),23,bold=True)
    line([(48,697),(1412,697)],'#c6d4de',1)
    label(48,735,'灰底为两种行人走向尚未分化的时段。仅展示第 5–13 秒，圆点为各回合最小值。碰撞按仿真器原生接触判定。',20,gray)
    return im.resize((1460,784),Image.Resampling.LANCZOS)


def main(mode):
    guard()
    cases, result = recount()
    print(result['stats'])
    img = chart(cases)
    guard()
    if mode == 'create':
        OUT.mkdir()
        write(OUT/'PAIRS.json', result)
        with (OUT/'CROSSING.png').open('xb') as f:
            img.save(f, format='PNG')
    elif mode == 'triggers':
        assert read(OUT/'PAIRS.json') == result
        write(OUT/'TRIGGERS.json', triggers(cases, result))
    elif mode == 'verify':
        assert read(OUT/'TRIGGERS.json') == triggers(cases, result)
        assert read(OUT/'PAIRS.json') == result
        with Image.open(OUT/'CROSSING.png') as src:
            assert src.tobytes()==img.tobytes()
        if not (OUT/'LOCAL_READBACK.json').exists():
            receipt([HERE, OUT/'PAIRS.json', OUT/'TRIGGERS.json', OUT/'CROSSING.png', BASE/'LOCAL_READBACK.json',
                     DOC/'NAVIGATION_PRIOR_ART_20261215.md', DOC/'NAVIGATION_MECHANISM_20261215.md'],
                    OUT/'LOCAL_READBACK.json')
        check_receipt(OUT/'LOCAL_READBACK.json')
    else:
        assert mode == 'check'


if __name__ == '__main__':
    with (RUN/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main(sys.argv[1])

