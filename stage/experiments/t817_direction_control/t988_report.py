"""Render and seal T988 tables only after audit and per-frame clearance validation."""
from pathlib import Path
import re,fcntl,sys
import t988_ledger
from t988_readback import D,E,R,OUT,REPORT,prior,read,write,t,s,fixed
DOC=D/'T988_AXES_RESULTS.md'
IMG=D/'T988_AXES.png'
REC=REPORT/'LOCAL_READBACK.json'
FROZEN=D/'T989_CLEARANCE_DESIGN_SHA256.txt'
EXPECTED='cf31d27cb85d3ffa9692354ded1f71dd8147ce850f51f71c492f61455da55e4c'
def locked():
    assert fixed.sha(FROZEN)==EXPECTED
    for row in FROZEN.read_text().splitlines():
        h,p=row.split('  ')
        assert fixed.sha(fixed.ROOT/p)==h

def build(a,detail,ledger):
    analysis=a['analysis'];support=analysis['support']
    drive=support['arms']['drive'];steer=support['arms']['steer']
    f,r=drive['front'],drive['rear']
    decision='通过，允许单独登记连续净空预测' if support['eligible'] else '未通过，停止本条预测与策略训练'
    hdr=['# T988　把驱动与转向分开后，安全到达如何变化？','',
        '2026 年 12 月 15 日。**独立复算通过。预定的单轴干预条件'+decision+'。** 96 个独立训练起点，未更新控制器。所有分支都由同一冻结策略续行，结果只表示改变一拍后的实际后果。','',
        '![相同转向下的驱动效应和转向对照](T988_AXES.png)','',
        '## 预先规定的驱动判定','',
        '固定转向，驱动指令从较小值改为较大值。对于干预前净空达标且代价绝对差至少 0.01 的配对，若代价降低则记 +1，升高记 −1。其他起点均记 0。前紧和后紧各除以全部 48 个起点。D 是后紧均值减去前紧均值，取值从 −2 到 +2。','',
        '前紧净票为 %d/48，后紧为 %+d/48。D = %+.4f，按前后和早晚分层、整起点重抽 10,000 次的 95%% 区间为 [%+.4f, %+.4f]。计数差不等于安全到达率的变化。'%(f['lower']-f['higher'],r['lower']-r['higher'],support['difference'],*support['ci']),'']
    criteria=[
        ('单轴各至少 88 对且早期全有',all(g['all']['observed']>=88 and g['front_early']['observed']==g['rear_early']['observed']==24 for g in (drive,steer))),
        ('驱动两层各至少 12 个有效差',min(f['active'],r['active'])>=12),
        ('前紧升高、后紧降低各占有效差至少 60%',5*f['higher']>=3*f['active'] and 5*r['lower']>=3*r['active'] and min(f['active'],r['active'])>0),
        ('早晚两组分别均为预定反向关系',all(drive['front_'+k]['higher']>drive['front_'+k]['lower'] and drive['rear_'+k]['lower']>drive['rear_'+k]['higher'] for k in ('early','late'))),
        ('D 至少 0.25',support['difference']>=.25),('区间下限大于零',support['ci'][0]>0),
        ('无工程缺测或越界',a['missing']==a['totals']['boundary']==0)]
    assert all(v for _,v in criteria)==support['eligible']
    hdr += ['**'+tag+'**　'+('、'.join(k for k,v in criteria if v==val) or '无')+'。\n' for tag,val in [('未满足',False),('满足',True)]]
    hdr+=['## 两种单轴干预','',
          '|改变维度及分层|实测 / 分配|前缀合格|有效差|代价降低 / 升高|安全翻转|挽回 / 原不安全|损伤 / 原安全|两端均 0 / 均 1|',
          '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for axis,label in [('drive','驱动'),('steer','转向')]:
        groups=support['arms'][axis]
        for key,name in [('front_early','前紧早'),('front_late','前紧晚'),('rear_early','后紧早'),('rear_late','后紧晚'),('front','前紧'),('rear','后紧'),('all','全部')]:
            b=groups[key]
            hdr.append(('|'+label+' · '+name+'|{observed}/{roots}|{valid}|{active}|{lower} / {higher}|{switches}|{rescue}/{unsafe_center}|{harm}/{safe_center}|{saturated_zero} / {saturated_one}|').format(**b))
    hdr+=['','“降低 / 升高”指较大的原生指令相对较小指令的未来峰值代价变化，只统计有效差。横穿方向在各层均衡，不能把较大转向解释为统一的避让方向。两次干预只有一条安全时记作翻转。挽回与损伤只要求至少一次干预改变原安全标签，分母含未触发者。各起点只用一个时刻，早晚来自不同起点。','',
        '以下净空差统计全部实测对，含饱和与小差。绝对差取两分支未来最低车身净空之差的绝对值。两人入带按单条轨迹分别进入过前、后行人 10 cm 带计，两个时刻可以不同。','',
        '|轴与分层|净空绝对差中位数（mm）|仅较大指令安全 / 安全翻转|两人均曾入带 / 分支数|','|---|---:|---:|---:|']
    for axis,label in [('drive','驱动'),('steer','转向')]:
        for side,part in [('front','前紧'),('rear','后紧'),('all','全部')]:
            q=detail['detail'][axis+'_'+side]
            median='—' if q['median_abs_mm'] is None else '%.2f'%q['median_abs_mm']
            hdr.append('|%s · %s|%s|%d/%d|%d/%d|'%(label,part,median,len(q['larger_safe_on_switch']),len(q['switch']),q['both_bands'],q['observed']*2))
    hdr+=['','## 终局、预算及审计','',
          '|轨迹|条数|到达|安全到达|前撞|后撞|停车接触|超时|越界|物理步|决策|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for key,label in [('center','冻结中心'),('drive_a','驱动较小'),('drive_b','驱动较大'),('steer_a','转向较小'),('steer_b','转向较大'),('all','合计')]:
        q=a['totals'] if key=='all' else detail['exposures'][key]
        hdr.append(('|'+label+'|{n}|{arrival}|{clear}|{front}|{rear}|{stopped}|{timeout}|{boundary}|{steps:,}|{decisions:,}|').format(**q))
    rs=list(ledger.values())
    events=[v for x in rs for v in x['observed_changes']]
    gpu=detail['gpu']
    audit='空闲 GPU 与 CPU 核对了 {:,} 帧的三路净空最小值。'.format(gpu['frames']) if gpu['enabled'] else 'GPU 不可用，本次逐帧复核为 CPU。'
    hdr+=['','安全到达要求到达目标且每个 2 ms 采样的最低净空至少 5 cm。停车接触是碰撞子集。实测总数含同起点分支，不能当作独立策略成功率。未配对的计划起点为 %d 个，工程缺测为 %d。'%(96-drive['all']['observed'],a['missing']),'',
        '首次零步兼容预览缺少干预字段，0 次有效预览、0 个物理步。失败和原登记保留。单独登记恢复后两次零步核对各 96 个起点，检查非干预维与中心逐位相同。独立进程禁用步进，重建中心前缀、指令和终止判据，另核 {:,} 个关键几何帧。{}共核 40 个恢复阶段进程身份及两个服务主进程退出。'.format(a['geometry_rechecked'],audit),'',
        'Stage 使用 8–15、24–31。中心与干预各 16 名工人，实际批数分别为 {}、{}。共 {:,} 次隔离采样，重叠 {} 次，记录涉及 Phase 的重叠状态变化 {} 次。Stage 工人暂停并恢复 {} 次，未操作 Phase。抽样不能排除采样间隔内的短时共享。'.format(*(len(a['resources'][n]['waves']) for n in ('center','measure')),sum(x['samples'] for x in rs),sum(x['overlap_samples'] for x in rs),sum('phase' in v['owners'] for v in events),sum(len(x['events']) for x in rs)),'',
        '原件与代码 {:,} 项本地 SHA-256 逐件读回，远端未核。两个维度分别改变，无法估计交互效应。连续控制的后续反馈仍可改变两维动作，不能把效果解释成孤立的车辆开环动力学规律。未做真实策略更新、全场或外部验收。'.format(len(read(OUT/'LOCAL_READBACK.json')['members'])),'',
        '[事前判据](T988_AXES_PROTOCOL.md) · [来源](T988_AXES_SOURCES.md) · [预览恢复](T988_AXES_RECOVERY.md) · [登记](T988_AXES_RECOVERY_AUTHORIZATION.json) · [逐轨迹](../../../runs/t817_direction_control/t988_axes_recovery/score/RESULT.json) · [独审](../../../runs/t817_direction_control/t988_axes_recovery/audit/RESULT.json) · [原件](../../../runs/t817_direction_control/t988_axes_recovery/LOCAL_READBACK.json) · [逐帧与逐对](../../../runs/t817_direction_control/t988_report/DETAIL.json) · [资源](../../../runs/t817_direction_control/t988_report/ISOLATION.json) · [图文收据](../../../runs/t817_direction_control/t988_report/LOCAL_READBACK.json)']
    return '\n'.join(hdr)+'\n'

def process(stage):
    locked()
    assert not s.cal.resource()['overlap'] and not REC.exists()
    a,score,proc=prior()
    ledger=t988_ledger.summary()
    dt=read(REPORT/'DETAIL.json')
    assert dt['procs']==proc and dt['receipt']==fixed.sha(OUT/'LOCAL_READBACK.json')
    body=build(a,dt,ledger)
    if stage=='render':
        assert not DOC.exists()
        write(REPORT/'ISOLATION.json',ledger)
        with DOC.open('x') as fp:fp.write(body)
        print(body)
        return
    assert stage=='seal' and DOC.read_text()==body and IMG.stat().st_size>10000
    assert read(REPORT/'ISOLATION.json')==ledger
    files={DOC,IMG,FROZEN,REPORT/'ISOLATION.json',REPORT/'DETAIL.json',s.HERE,s.FIRST,s.AUTH,s.CHAIN,s.PROTO,s.SOURCES,s.FIX,OUT/'LOCAL_READBACK.json',
           OUT/'score/RESULT.json',OUT/'audit/RESULT.json',OUT/'schedule/RESULT.json',s.OLD/'FAILURE_zero.json',D/'NEXT_AFTER_T986.md',
           *[E/('t988_'+v+'.py') for v in ('pairs','independent','workers','trial','ledger','report','readback','figure')]}
    for name in ['center','measure']:
        files.update([OUT/name/'SAMPLING.json',OUT/name/'ISOLATION.jsonl'])
    for target in re.findall(r'\]\(([^)]+)\)',body):
        ref=(D/target).resolve()
        if ref!=REC:assert ref in files and ref.is_file(),ref
    assert sum(f.stat().st_size for p in [s.OLD,OUT,REPORT] for f in p.rglob('*') if f.is_file())+sum(p.stat().st_size for p in files)<960*2**20
    t.receipt(sorted(files),REC)
    print(len(files),fixed.sha(REC),a['analysis']['support']['eligible'])
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        process(sys.argv[1])
