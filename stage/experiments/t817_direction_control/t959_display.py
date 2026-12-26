"""Offline paired endpoints and native statistics. Zero model or simulator calls."""
from pathlib import Path
from statistics import median
import math,fcntl,sys
from PIL import Image,ImageDraw,ImageFont
import numpy as np
from t954_failure_recount import RUN,DOC,guard,check_files,read
from t905_panel import write,receipt
HERE=Path(__file__).resolve()
BASE=RUN/'t959_paired'
OUT=RUN/'t959_display'
ARMS=['T950','pulse','reward','T952']
NAMES=['T950 跟踪','固定提前推进','仅回报','T952 含安全代价']

def summarize():
    guard()
    checked=check_files(BASE)
    a=read(BASE/'audit/RESULT.json')
    assert a['state']=='AUDIT_PASS' and not a['missing']
    seen=set()
    for f in sorted((BASE/'test').glob('slot*/*/DONE.json')):
        guard();r=read(f)
        key,arm=r['key'],r['arm']
        assert (key,arm) not in seen
        seen.add((key,arm))
        t=a['items'][arm][key]
        g=np.load(f.with_name('geometry.npy'),allow_pickle=False,mmap_mode='r')
        raw=np.fromfile(f.with_name('physics.f64'),'<f8').reshape(-1,17)
        assert len(raw)==t['steps']==r['steps'] and len(g)==len(raw)+1
        assert not raw[:-1,3:7].any() and np.array_equal(g[1:,:2],raw[:,:2])
        final=next(name for name,i in [('collision',3),('boundary',6),('arrival',4),('timeout',5)] if raw[-1,i])
        assert final==t['outcome'] and t['min_gap']==g[:,20:23].min()
        assert t['clear']==bool(final=='arrival' and g[:,20:23].min()>=.05)
        assert t['stopped_hit']==bool(raw[-1,3] and math.dist(raw[-1,:2],raw[-501,:2])<.025)
    assert len(seen)==192
    pairs={}
    for arm in ARMS[:-1]:
        diff=a['comparisons'][arm]
        pairs[arm]={}
        for mode in ['all','B','C','D']:
            rows=[p for p in diff['pairs'] if mode=='all' or p['key'].endswith(mode)]
            common=[p for p in rows if p['seconds'] is not None]
            pairs[arm][mode]=dict(added_clear=sum(p['delta']==1 for p in rows),lost_clear=sum(p['delta']==-1 for p in rows),
                common=len(common),lower_clearance=sum(p['cm']<0 for p in common),
                cm=median(p['cm'] for p in common) if common else None,slower=sum(p['seconds']>0 for p in common),
                seconds=median(p['seconds'] for p in common) if common else None)
        assert pairs[arm]['all']['added_clear']-pairs[arm]['all']['lost_clear']==sum(diff['root_delta'])
    return a,dict(checked=checked,pairs=pairs)

def draw(a):
    im=Image.new('RGB',(2160,1340),'#FFFFFF');pen=ImageDraw.Draw(im)
    fonts={}
    def text(x,y,s,n=28,c='#152C42',bold=False,anchor='lm'):
        k=n,bold
        if k not in fonts:
            fonts[k]=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-'+('Bold' if bold else 'Regular')+'.ttc',n,index=2)
        pen.text((x,y),s,fill=c,font=fonts[k],anchor=anchor)
    text(76,82,'恢复推进能否同时保住到达与净空？',56,bold=True)
    text(78,164,'16 个新起点，每个起点三种运动条件。相同编号共享前 8 秒，逐格比较同一任务。',32,'#466077')
    color={'clear':'#087D70','narrow':'#E3AA40','collision':'#C75144','timeout':'#526E95','boundary':'#6B4185'}
    for j,(k,label) in enumerate(zip(color,['到达且净空 ≥ 5 cm','到达但净空不足','碰撞','超时','越界'])):
        x=[78,515,930,1150,1370][j]
        pen.rounded_rectangle((x,222,x+37,259),6,fill=color[k]);text(x+53,239,label,28)
    for m,(v,title) in enumerate(zip('BCD',['恒速横穿','第 8 秒变速','第 8 秒折返'])):
        y=335+301*m
        text(78,y,title,34,bold=True)
        text(1810,y,'达标',26,'#466077',True,'mm');text(1990,y,'到达',26,'#466077',True,'mm')
        for i in range(16):
            text(442+82*i,y,f'{i:02}',24,'#607485',False,'mm')
        for j,arm in enumerate(ARMS):
            y0=y+54+j*51
            text(78,y0,NAMES[j],29,bold=j==3)
            rec=a['variants'][arm][v]
            for i in range(16):
                t=a['items'][arm][f'{i:02}{v}']
                k=('clear' if t['clear'] else 'narrow') if t['outcome']=='arrival' else t['outcome']
                x=442+82*i
                pen.rounded_rectangle((x-37,y0-21,x+37,y0+21),5,fill=color[k])
                if t['stopped_hit']:text(x,y0,'停',21,'white',True,'mm')
            text(1810,y0,str(rec['clear'])+'/16',28,'#087D70',True,'mm')
            text(1990,y0,str(rec['arrival'])+'/16',28,'#152C42',j==3,'mm')
    pen.line((78,1231,2082,1231),fill='#D7E1E5',width=2)
    text(78,1277,'“停”表示接触前 1 秒车心位移不足 2.5 cm。净空按每个物理步采样，不能解释为连续时间安全保证。',28,'#466077')
    im.save(OUT/'PAIRED.png')

if __name__=='__main__':
    with (RUN/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);guard()
        a,r=summarize();OUT.mkdir();write(OUT/'DETAIL.json',r);draw(a);guard()
        receipt([HERE,OUT/'DETAIL.json',OUT/'PAIRED.png',BASE/'LOCAL_READBACK.json',BASE/'audit/RESULT.json'],OUT/'LOCAL_READBACK.json')
        print(a['groups'],r['pairs'])
