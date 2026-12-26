"""Read finalized T948 archives only. Count alerts independently of producer code."""
from pathlib import Path
import fcntl,sys,os
import numpy as np
import t948_lead as core
from t948_lead import read,write,base,fixed,guard,t,end,OUT,AUTH
HERE=Path(__file__).resolve()
DEST=fixed.RUNS/'t948_report'
def calculate():
    t.check_receipt(OUT/'LOCAL_READBACK.json')
    audit=end('audit')
    assert audit['state']=='AUDIT_PASS' and audit['score_sha']==fixed.sha(OUT/'score/RESULT.json')
    assert audit['fit_sha']==fixed.sha(OUT/'fit/RESULT.json')
    original=end('score');records=[];isolation={}
    packets={k:[] for k in audit['packet_scores']}
    for name in ('train','test'):
        isolation[name]=read(OUT/name/'SAMPLING.json')
        for j,cpu in enumerate(isolation[name]['cpus']):
            s=read(OUT/name/f'slot{j}/START.json')
            assert fixed.base.service.startticks(s['pid'])!=s['ticks'] and s['cpu']==cpu
    for j,r in enumerate(end('test')):
        guard()
        folder=OUT/'test'/f'slot{j%16}'/str(j//16)
        a=np.fromfile(folder/'physics.f64','<f8').reshape(-1,17)
        n=len(a);col=bool(a[-1,3]);arrive=r['outcome']=='arrival'
        assert not np.any(a[:-1,3:7]) and n==r['steps']
        stop=bool(col and n>500 and np.hypot(*(a[-1,:2]-a[-501,:2]))<.025)
        detail=original['items'][j]
        assert stop==r['stopped_hit']==detail['stopped_hit'] and detail['key']==r['key'] and detail['arm']==r['arm']
        with np.load(OUT/'score'/f'packet{j:02d}.npz',allow_pickle=False) as z:
            assert np.array_equal(z['steps'],np.arange(0,n,100))
            for name,buf in packets.items():
                span=int(name[-3:])
                for step,value in zip(z['steps'],z[name],strict=True):
                    if col or arrive or step+span<=n:
                        buf.append((float(value),bool(col and n<=step+span)))
            record=dict(arm=r['arm'],key=r['key'],episode=j,steps=n,outcome=r['outcome'],stopped=stop,
                        gap=r['min_gap'],raw=r['raw_min'],first_stop_s=detail['first_stop_s'],band=detail['in_swept_band'])
            for method in ('memory','five'):
                prob=z[method+'400']
                alarm=[k*100 for k,v in enumerate(prob) if v>=.5]
                timely=[k for k in alarm if col and n-400<=k<=n-200]
                lead=n-min(timely) if timely else None
                false=bool(arrive and alarm)
                assert lead==detail[method]['lead_steps'] and false==detail[method]['false_arrival']
                late=bool(col and not timely and any(k>n-200 for k in alarm))
                assert late==detail[method]['late_only']
                assert bool(col and not timely and not late)==detail[method]['miss']
                record[method]=dict(lead_s=lead/500 if lead is not None else None,false_arrival=false,
                    alarm_steps=alarm,max_p=float(prob.max()),early=bool(col and any(v<n-400 for v in alarm)))
                if stop and lead is not None:
                    # Descriptive only. The registered event still uses the final 1 s.
                    step=n-lead
                    assert step>500
                    record[method]['displacement_m_at_warning']=float(np.linalg.norm(a[step-1,:2]-a[step-501,:2]))
                    record[method]['speed_mps_at_warning']=float(z['X'][step//100,0,7])
            idx=max(0,(n-200)//100)
            record['last_eligible']=dict(step=idx*100,lead_s=(n-idx*100)/500,
                memory=float(z['memory400'][idx]),five=float(z['five400'][idx]),
                ttc_s=float(z['X'][idx,0,3]) if z['X'][idx,0,3]<=2 else None,
                speed=float(z['X'][idx,0,7]),estimated_track_age=float(z['X'][idx,0,6]),
                braking_distance_m=float(z['reference_brake_m'][idx]) if np.isfinite(z['reference_brake_m'][idx]) else None)
        if col:
            with np.load(folder/'trace.npz',allow_pickle=False) as z:
                targets=[int(name.split('_')[-1]) for name in r['contacts']]
                seen=np.flatnonzero(np.isin(z['ids'],targets).any(1))*100
            record['seen_before']=bool((seen<=n-200).any())
            record['seen_during']=bool(((seen<=n-200)&(seen>=n-400)).any())
            record['last_seen_lead_s']=(n-int(seen[-1]))/500 if len(seen) else None
            assert record['seen_before']==detail['hit_visible_early'] and record['seen_during']==detail['hit_in_window']
        records.append(record)
    for name,buf in packets.items():
        metrics=audit['packet_scores'][name]
        tp=sum(p>=.5 and y for p,y in buf)
        fp=sum(p>=.5 and not y for p,y in buf)
        pos=sum(y for _,y in buf)
        assert [len(buf),pos,tp,fp,pos-tp]==[metrics[k] for k in ('n','positive','tp','fp','fn')]
        assert metrics['precision']==(tp/(tp+fp) if tp+fp else None)
        assert abs(sum((p-int(y))**2 for p,y in buf)/len(buf)-metrics['brier'])<1.e-12
    byarm={}
    for arm in ['T934','T945','brake','regular','all']:
        group=[r for r in records if r['arm']==arm or arm=='all' or (arm=='regular' and r['arm']!='brake')]
        hits=[r for r in group if r['stopped']]
        safe=[r for r in group if r['outcome']=='arrival']
        paired=lambda a,b:sum((r['memory']['lead_s'] is not None)==a and (r['five']['lead_s'] is not None)==b for r in hits)
        byarm[arm]=dict(n=len(group),arrived=len(safe),above_5cm=sum(r['gap']>=.05 for r in safe),
            raw_above_5cm=sum(r['raw']>=.05 for r in safe),events=len(hits),
            in_band=sum(r['band'] is True for r in hits),premature=sum(r['memory']['early'] for r in hits),
            both=paired(True,True),only_memory=paired(True,False),only_five=paired(False,True),neither=paired(False,False))
        for method in ['memory','five']:
            a=audit['summary'][method][arm]
            assert a['events']==len(hits) and a['timely']==sum(r[method]['lead_s'] is not None for r in hits)
            assert a['false_arrival']==sum(r[method]['false_arrival'] for r in safe)
    return dict(state='RECOUNT_PASS',byarm=byarm,isolation=isolation,items=records,
        packet_checks=list(packets),raw_receipt=fixed.sha(OUT/'LOCAL_READBACK.json'),audit_sha=fixed.sha(OUT/'audit/RESULT.json'))
def chart(report):
    # Static scientific figure. One row per stopped impact, no imputation for missing alerts.
    from PIL import Image,ImageDraw,ImageFont
    font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    def face(size):return ImageFont.truetype(font,size,index=2)
    events=[r for r in report['items'] if r['stopped']]
    h=345+max(len(events),1)*54
    im=Image.new('RGB',(1560,h),'white');d=ImageDraw.Draw(im)
    def text(x,y,msg,size=23,ink='#162e46',anchor='lm'):
        d.text((x,y),msg,font=face(size),fill=ink,anchor=anchor)
    text(46,49,'停车后碰撞的预警提前量',37)
    text(46,105,'每行一条留出轨迹，显示碰撞前 0.4–0.8 秒内最早的有效预警。',24,'#38546e')
    text(46,163,'冻结策略 / 起点',23);text(380,163,'距碰撞的秒数',23)
    text(1185,163,'记忆',23,'#007e74');text(1310,163,'五包',23,'#bd6312')
    text(1495,163,'回波',23,anchor='rm')
    top=200;bottom=h-125
    def X(t):return 380+int(727*(.8-t)/.4)
    d.rectangle((380,top,1107,bottom),fill='#eff8f7')
    for i in range(5):
        t=.8-.1*i;x=X(t)
        d.line((x,top,x,bottom),fill='#c1d8db',width=2)
        text(x,bottom+24,f'{t:.1f}',21,anchor='mm')
    if not events:text(56,top+27,'无符合定义的停车后碰撞')
    for i,r in enumerate(events):
        y=top+27+54*i
        if i:d.line((44,y-27,1510,y-27),fill='#e4eaee')
        text(46,y,('制动探针' if r['arm']=='brake' else r['arm'])+' / '+r['key'],21)
        for tag,color,off,x in [('memory','#007e74',-7,1185),('five','#bd6312',7,1310)]:
            num=r[tag]['lead_s']
            if num is not None:
                q=X(num);d.ellipse((q-7,y+off-7,q+7,y+off+7),fill=color)
            text(x,y,f'{num:.3f}' if num is not None else '—',21,color)
        text(1495,y,'有' if r['seen_during'] else '无',21,anchor='rm')
    text(46,h-51,'— 表示窗口内未报警。回波指预警窗口内至少一束雷达命中致碰者。制动探针只用于诊断。',22,'#38546e')
    with (DEST/'LEAD.png').open('xb') as f:im.save(f,format='PNG')
if __name__=='__main__':
    with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);guard()
        if sys.argv[1]=='recount':
            assert not DEST.exists()
            data=calculate();DEST.mkdir()
            write(DEST/'RECOUNT.json',data);chart(data);print(data['byarm'])
        elif sys.argv[1]=='seal':
            t.check_receipt(OUT/'LOCAL_READBACK.json')
            d=read(DEST/'RECOUNT.json')
            assert d['audit_sha']==fixed.sha(OUT/'audit/RESULT.json')
            files=[HERE,DEST/'RECOUNT.json',DEST/'LEAD.png',OUT/'LOCAL_READBACK.json',core.cal.OUT/'LOCAL_READBACK.json',
                   base.DOC/'T947_RANGE_RESULTS.md',base.DOC/'T948_LEAD_RESULTS.md']
            t.receipt(files,DEST/'LOCAL_READBACK.json')
