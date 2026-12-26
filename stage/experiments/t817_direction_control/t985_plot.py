"""T985. Render only audited, complete, fixed-denominator training data."""
from pathlib import Path
from t962_manuscript import start, line, rect, text, BLUE, TEAL, RUST, INK, GRAY, LIGHT
from t985_independent import independent

# A solid plus or minus marks a change relative to the deterministic reference.
LEGEND = (
    ('挽回', '原未安全到达，至少一条安全', TEAL),
    ('损伤', '原安全到达，至少一条不安全', RUST),
    ('保持', '原安全，两条仍安全', '#86B8C8'),
    ('未改善', '原不安全，两条仍不安全', '#57647E'),
    ('无配对', '未满足抽样条件', '#E7EAED'),
)


def _category(row, when):
    pair = row[when]
    if pair is None:
        return 4
    if row['center']:
        return 2 if all(pair['clear']) else 1
    return 0 if any(pair['clear']) else 3


def _figure(a):
    assert a['state'] == 'AUDIT_PASS' and a['missing'] == a['actor_updates'] == 0
    study = a['analysis']
    rows = sorted(study['table'], key=lambda r: r['key'])
    assert [r['key'] for r in rows] == [f'L{i:02d}' for i in range(96)]
    sup = study['support']
    assert {k: sup[k] for k in ('early', 'late', 'passed')} == independent(rows)
    width, height = 1032, 416
    surface, ctx = start(width, height)

    def label(x, y, w, s, size=10.5, color=INK, bold=False, align=0):
        h = text(ctx, x, y, w, str(s), size, color, bold, align)
        assert h < 1.85 * size, (s, x, y, w, h)

    def tile(x, y, idx):
        rect(ctx, x, y, 11.5, 11.5, LEGEND[idx][2])
        if idx in (0, 1):
            line(ctx, x+2.25, y+5.75, x+9.25, y+5.75, '#FFFFFF', 1.45)
            if idx == 0:
                line(ctx, x+5.75, y+2.25, x+5.75, y+9.25, '#FFFFFF', 1.45)
        if idx == 4:
            line(ctx, x+2.25, y+9.25, x+9.25, y+2.25, '#99A7B3', .9)

    label(21, 10, 750, '改变一拍动作后，哪些起点出现了安全替代？', 18.2, BLUE, True)
    label(756, 17, 254, 'T985    /    独立训练场    ·    96 个起点', 10.6, TEAL, True, 2)
    label(22, 43, 990, '早期固定在第 1 秒。晚期取此后首次满足条件的一拍，后方行人此前至少两包可见、上一拍有回波、本拍整圆离开视场且无回波。动作只改变 0.2 秒。', 11, GRAY)
    line(ctx, 22, 70, 1010, 70, LIGHT, .8)
    for j, (x, w) in enumerate(((22, 219), (246, 219), (470, 172), (647, 194), (846, 163))):
        title, body, _ = LEGEND[j]
        tile(x, 84, j)
        label(x+16, 81, w-16, title+' · '+body, 9.8, INK, False)
    line(ctx, 22, 109, 1010, 109, LIGHT, .8)

    # Each side has a distinct sequence of 48 start IDs. Read matched times vertically.
    left, pitch = 105, 13.125
    cols = (('observed', '有配对', 756), ('valid', '有效', 811),
            ('active', '有效差', 866), ('rescue', '挽回', 921), ('harm', '损伤', 976))
    for h, (side, title) in enumerate((('front', '前紧'), ('rear', '后紧'))):
        y = 119 + 85*h
        subset = [r for r in rows if r['side'] == side]
        assert len(subset) == 48
        label(22, y, 81, title+' · 48', 10.6, BLUE, True)
        for j, row in enumerate(subset):
            label(left+pitch*j-1, y+1, 13.5, row['key'][1:], 8.5, GRAY, False, 1)
        for _, heading, x in cols:
            label(x-25, y, 50, heading, 10, GRAY, True, 1)
        for i, (when, title2) in enumerate((('early', '早期'), ('late', '晚期'))):
            ty = y+25+23*i
            if h == i == 1:
                rect(ctx, 20, ty-5, 990, 22, '#EFF6F6')
            label(36, ty-3, 52, title2, 10.7, INK, False, 0)
            cats = [_category(row, when) for row in subset]
            stats = sup[when][side]
            assert cats.count(0) == stats['rescue'] and cats.count(1) == stats['harm']
            assert cats.count(4) == 48-stats['observed']
            for j, cat in enumerate(cats):
                tile(left+pitch*j, ty, cat)
            for key, _, x in cols:
                col = {'rescue': TEAL, 'harm': RUST}.get(key, BLUE)
                label(x-25, ty-4, 50, stats[key], 11.6, col, True, 1)
        line(ctx, 22, y+73, 1010, y+73)

    rear = sup['late']['rear']
    label(22, 296, 139, '后紧晚期 · 样本门槛', 12.5, BLUE, True)
    for i, (key, name, threshold) in enumerate((('valid', '有效配对', 12), ('active', '有效代价差', 8), ('rescue', '挽回', 2))):
        x, n = 175+208*i, rear[key]
        ok = n >= threshold
        color = TEAL if ok else RUST
        rect(ctx, x, 291, 196, 30, '#EAF5F3' if ok else '#FBF0EC')
        label(x+9, 297, 75, name, 10.8, BLUE)
        label(x+79, 295, 108, f'{n}  '+('≥' if ok else '<')+f'  {threshold}', 13.2, color, True, 1)
    label(803, 295, 205, '三项均满足' if sup['passed'] else '未满足全部门槛',
          13, TEAL if sup['passed'] else RUST, True, 2)
    line(ctx, 22, 334, 1010, 334, LIGHT, .8)
    label(22, 344, 986, '每格对应一个起点，编号省略 L。同一层上下两行逐列配对。“有效”表示分岔前及当帧最低净空至少 5 cm。“有效差”要求有效配对的未来峰值代价差绝对值至少为 0.01。', 10.4, GRAY)
    label(22, 367, 986, '安全到达要求进入目标区且全程最低净空至少 5 cm。挽回与损伤按起点计数，只描述两次探索中出现的结果，不能解读为策略成功率。', 10.4, GRAY)
    label(22, 389, 986, '未采到动作对的起点仍计入各层分母。没有配对无法说明已经安全，也不能排除仍有可用动作。', 10.4, GRAY)
    return surface


def plot(a, path):
    """Write exactly one new PNG. Caller owns the Stage writer lock."""
    surface = _figure(a)
    with Path(path).open('xb') as f:
        surface.write_to_png(f)
    surface.finish()
