"""T1150. Validate raw provenance and identities, illustrate the registered component substitutions, and close locally."""
import datetime,hashlib,os,re,sys,subprocess,time
from t1150_io import x,R,D,E,O,BASE,REG,STATUS,PRIOR,run,check,get,retired,verify,rel,services
REPORT=D/'T1150_CONTACT_REPORT.md';PLAN=O/'CLOSE_PLAN.json'
ENTRY="**T1150 原 27 个未报窗来自 11 条后轮接触轨迹。实测车姿与真实行人下，倾斜投影同步 600/600，完整阴性误报 0/706。仅事后重建门通过，独审一致，Actor NO-GO。** [报告](day_20261206/global_static_fixed_panel/T1150_CONTACT_REPORT.md) · [协议](day_20261206/global_static_fixed_panel/T1150_CONTACT_PROTOCOL.md) · [原始路径](../runs/t817_direction_control/t1150_contact/REGISTRATION.json) · [部件](../runs/t817_direction_control/t1150_contact/EPISODES.json) · [分量图](../runs/t817_direction_control/t1150_contact/motion.png) · [逐窗](../runs/t817_direction_control/t1150_contact/CASES.json) · [主结果](../runs/t817_direction_control/t1150_contact/RESULT.json) · [独审](../runs/t817_direction_control/t1150_contact/INDEPENDENT.json) · [读回](../runs/t817_direction_control/t1150_contact/LOCAL_READBACK.json) · [收据](../runs/t817_direction_control/t1150_contact/RECEIPT.sha256)\n\n仅 T1097 已见 TRAIN。按积分前车姿重建，改成步后会丢 4 条。单修轮心补回 19 窗又丢 9 窗，再计倾斜补余下 17 窗。五个临界窗最大车姿项均为偏航。保留六帧行人估计，原外推、单换实测偏航、合换实测横移与偏航的同一步命中为 385、316、450 / 600，阴性误报 11、13、1 / 706，临界同步 2、3、4 / 5。B6 换全车姿仍余 +0.26144 mm。两起点 0/18 守住全程双人 50 mm。完整开发后碰 1/6，Q 884/972，44/837 超距，同拍支持、风险、方向和工程门未全过。每路 1,944 个静态查询，零新增积分、模型查询、拟合、优化器或真实 Actor 更新。闭环收益未测，远端未核。\n\n下一候选先查 T1132–35、T1140、T1145、T1149–50 及此后登记，仅 TRAIN 保持原行人估计，检验可见六帧速度、上一拍动作与当前候选动作能否联合预测横移和偏航。先一拍，后验至 300 步，保留 B6、全部阴性、前碰、删失和双人 50 mm。禁用未来控制或实测车姿作输入。尚未登记或启动，不重发本轮。\n\n"
EXPECTED={
  "INDEPENDENT": "dbb778e1605ef7decf3e2d631dbfac3d4c0ad0b9f9577b9029e1ca4dd394e290",
  "AUDIT_START": "03b067544754058b471bf9190847554edbc9526625e2902ecf6f3324e73b3c02",
  "CASES": "d99381a56a98e28c4a9d3fff8f433154789100bf2327c3a7c2d5a6733de2a1ac",
  "RESULT": "90bd45c6be19bb792d1a2f0d9cb2b15b09afaa6aca7bb9735ab093125dff1720",
  "REGISTRATION": "06525f289beb139aa9e684bc83279a1fb45f5b5d418c1013576c0d78057dd06c",
  "EPISODES": "3a226ad0983fa01e17a3cb8bde9e9ad5e31e44cf1626741d3bd851472bff9fa2",
  "STEPS": "446ecf68f1c2f90dda3ab5b8d403896192cdc288b36d1967cc213f94ea872de1",
  "START": "b87a68e2506a80de30366edf45acdf41487add44203aefd914be2108dd8a58a7"
}
def chart(summary):
    q=summary['groups']
    return [dict(mask=m,timing=v,fp=706-q['full']['est'][m][2],tail=q['tail']['est'][m][0]) for m,v in enumerate(q['rear']['est'])]
def render():
    from PIL import Image,ImageDraw,ImageFont
    from importlib.util import find_spec
    from pathlib import Path
    rows=chart(get('INDEPENDENT')['summary'])
    x.write(O/'FIGURE.json',dict(source=EXPECTED['INDEPENDENT'],timing=['same_step','early','no_alarm_by_contact'],person='estimated',rows=rows))
    root=Path(find_spec('matplotlib').origin).parent/'mpl-data/fonts/ttf'
    w,h=1540,892;im=Image.new('RGB',(w*2,h*2),'white');d=ImageDraw.Draw(im)
    ink='#142f42';muted='#496374';line='#d7e3e7';blue='#056e7b';brown='#b94b23';pale='#d9e2e9'
    def text(x0,y0,s,sz=21,col=ink,bold=False,align='lm'):
        font=ImageFont.truetype(str(root/('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf')),2*sz)
        a,b,c,e=d.textbbox((2*x0,2*y0),s,font=font,anchor=align)
        assert min(a,b)>=0 and c<=2*w and e<=2*h
        d.text((2*x0,2*y0),s,fill=col,font=font,anchor=align)
    def rect(a,b,c,e,f):d.rectangle([round(2*t) for t in (a,b,c,e)],fill=f)
    text(46,51,'Rear contact timing under recorded vehicle motion',35,ink,True)
    text(1494,52,'TRAIN   /   T1150',21,muted,True,'rm')
    text(47,104,'Each row replaces selected motion components with recorded values. The pedestrian estimate is fixed.',23,muted)
    rect(46,147,1494,148,line)
    text(48,196,'Components replaced',20,ink,True)
    text(421,196,'First alarm in 600 rear-contact windows',21,ink,True)
    text(1129,196,'Tail',21,ink,True,'mm');text(1350,196,'False alarms',21,ink,True,'mm')
    text(1129,236,'exact / 5',18,muted,False,'mm');text(1350,236,'706 full negatives',18,muted,False,'mm')
    for xx,c,legend in [(421,blue,'Same step'),(619,pale,'Early'),(758,brown,'No alarm by contact')]:
        rect(xx,227,xx+19,245,c);text(xx+29,236,legend,18,muted)
    labels=['None (baseline)','Longitudinal','Lateral','Longitudinal + lateral','Yaw','Longitudinal + yaw','Lateral + yaw','All three']
    for i,z in enumerate(rows):
        y=300+61*i
        if i%2==0:rect(42,y-29,1494,y+29,'#f3f7f8')
        text(49,y,labels[i],21,ink,i in [0,4,6])
        left=421
        for count,color in zip(z['timing'],[blue,pale,brown]):
            right=left+count;rect(left,y-18,right,y+18,color)
            text((left+right)/2,y,str(count),18,ink if color==pale else 'white',True,'mm')
            left=right
        assert left==1021
        text(1129,y,str(z['tail']),21,ink,True,'mm')
        rect(1234,y-6,1234+z['fp']*14,y+6,muted)
        text(1250+z['fp']*14,y,str(z['fp']),20,ink,True)
    rect(46,770,1494,771,line)
    text(48,807,'Tail events occurred at step 299 or 300. Each step is 2 ms. Overlapping windows share trajectories.',20,muted)
    text(48,850,'Recorded motion is available only after the event. These comparisons do not measure closed-loop safety.',20,ink,True)
    with (O/'motion.png').open('xb') as f:im.resize((w,h),Image.Resampling.LANCZOS).save(f,format='PNG')
    with Image.open(O/'motion.png') as img:assert img.size==(w,h);img.verify()
FUTURE={rel(O/n) for n in ['RECEIPT.sha256','LOCAL_READBACK.json','SHA256.txt']}
def files():
    return sorted(p for p in [*O.rglob('*'),*D.glob('T1150*'),*E.glob('t1150*')] if p.is_file())
def links():
    found=set()
    for folder,body in [(STATUS.parent,ENTRY)]+[(D,p.read_text()) for p in D.glob('T1150*.md')]:
        for k in re.findall(r'\]\(([^)]+)\)',body):
            if k.startswith('https://'):continue
            path=(folder/k).resolve()
            assert path.is_relative_to(x.ROOT) and (path.is_file() or rel(path) in FUTURE),k
            found.add(rel(path))
    return sorted(found)
def validate(g):
    check(g)
    for name,h in EXPECTED.items():assert x.sha(O/(name+('.npy' if name=='STEPS' else '.json')))==h
    docs={k:get(k) for k in ['REGISTRATION','START','RESULT','AUDIT_START','INDEPENDENT']}
    exits={k:retired(z) for k,z in docs.items()}
    for k,z in docs.items():
        assert z['cpu']==[14] and all(z[a]==v for a,v in BASE.items())
        assert all(type(n)==int and n>0 for n in exits[k])
        if k!='REGISTRATION':assert z['reg']==EXPECTED['REGISTRATION']
    assert exits['START']==exits['RESULT']==docs['AUDIT_START']['primary_retired']
    assert exits['AUDIT_START']==exits['INDEPENDENT']
    assert len(set(map(tuple,exits.values())))==3
    assert [d['wall_ns'] for d in docs.values()]==sorted(d['wall_ns'] for d in docs.values())
    reg=docs['REGISTRATION'];pins=reg['pins']
    assert len(pins)==1375 and len(reg['retired_predecessors'])==164
    for pid,ticks in reg['retired_predecessors']:retired(dict(pid=pid,ticks=ticks))
    v=docs['RESULT'];a=docs['INDEPENDENT']
    assert v['start']==EXPECTED['START'] and a['start']==EXPECTED['AUDIT_START']
    for d in [docs['AUDIT_START'],a]:assert d['result']==EXPECTED['RESULT']
    for d in [v,docs['AUDIT_START'],a]:
        assert d['cases']==EXPECTED['CASES'] and d['episodes']==EXPECTED['EPISODES'] and d['matrix']==EXPECTED['STEPS']
    assert a['status']=='PASS_INDEPENDENT_RECONSTRUCTION' and v['status']=='COMPLETE' and a['full_comparison']
    assert x.dumps(a['summary'])==x.dumps(v['summary'])
    for d in [a,v]:
        assert d['frames']==5454 and d['steps']==530869 and d['static_forward']==1944
        assert d['fixtures']==4 and d['pose_distances']==6837232 and d['clock_error']<=1.34e-15
        assert d['resources']['elapsed_s']<=210 and d['resources']['waits']==0
    assert v['peak_bytes']==11550720 and v['resources']['gpu'] and not a['resources']['gpu']
    assert a['step_error_mm']<7.68e-13 and a['case_error_mm']<6.83e-13 and a['contact_error_mm']==0
    s=a['summary'];q=s['groups'];ep=get('EPISODES');rows=get('CASES')
    assert s['gate'] and s['pass50']==270 and s['step_miss']==[11,11,7,0] and s['step_false']==[0]*4
    assert s['transitions']==[[0,0,600],[19,9,572],[17,0,583]]
    assert q['rear']['geo']==[[573,0,27],[573,0,27],[583,0,17],[600,0,0]]
    assert q['rear']['parts']=={'29':118,'31':112} and q['missed']['parts']=={'29':1,'31':10}
    for name,n in [('full',706),('front',216),('censored',692)]:assert q[name]['geo']==[[0,0,n]]*4
    assert len(ep)==648 and len(rows)==2214 and sum(v['n']==300 for v in rows.values())==709
    assert len(s['post_changed'])==4 and all(not ep[k]['contacts'][2] for k in s['post_changed'])
    assert set(s['post_changed'])&{k[:-2] for k in s['missed']}=={'T1097-F0048-V1-B8'}
    for name in ('est','true'):
        assert q['rear'][name+'_dominant']==[0,246,354,0] and q['tail'][name+'_dominant']==[0,0,5,0]
    assert get('FIGURE')['rows']==chart(s) and get('FIGURE')['source']==EXPECTED['INDEPENDENT']
    assert [v['fp'] for v in chart(s)]==[11,13,14,13,13,13,1,1]
    assert [v['tail'] for v in chart(s)]==[2,2,2,2,3,3,4,4]
    sib={k:z for k,z in rows.items() if k.endswith(':6') and k[:-5] in {e[:-5] for e in s['tail']}}
    assert len(sib)==18 and all(not z['pass50'] and 197<=z['first'][1]<=204 for z in sib.values())
    assert sum(z['label']=='full' for z in sib.values())==13
    assert [len({k[:j] for k in s['missed']}) for j in (-2,-5,-8)]==[11,8,8]
    fixes=[(z['hit'][0]>0,z['hit'][2]>0) for k,z in rows.items() if z['label']=='rear' and int(k[-1])==(ep[k[:-2]]['n']-1)//100]
    assert [fixes.count(pair) for pair in [(0,1),(1,0),(0,0),(1,1)]]==[8,4,3,215]
    report=REPORT.read_text()
    def signed(x,n):return f'{x:+.{n}f}'.replace('-','−')
    for key in sorted({k[:-2] for k in s['missed']}):
        v=ep[key];z=next(rows[k] for k in s['missed'] if k[:-2]==key)
        bits=[key[6:11]+' '+key[-2:],v['n'],sum(k[:-2]==key for k in s['missed']),v['contacts'][1][0][1],
            *[signed(z['mm'][j],6) for j in (0,2,3)]]
        line='|'+'|'.join(map(str,bits))+'|';assert line in report,line
    for k in s['tail']:
        z=rows[k];w=z['est'];nums=[w['mm'][0],*w['drop'],w['mm'][4],w['mm'][6],w['mm'][7],z['true']['mm'][7]]
        line='|'+k[6:-5]+' '+k[-4:-2]+'|'+str(z['n'])+'|'+'|'.join(signed(u,5) for u in nums)+'|'
        assert line in report,line
    for m in range(8):
        bits=[]
        for name in ['est','true']:
            fp=sum(z['label']=='full' and z[name]['hit'][m]>0 for z in sib.values())
            bits.extend([' / '.join(map(str,q['rear'][name][m])),q['tail'][name][m][0],fp,706-q['full'][name][m][-1]])
        line='|'+'|'.join(map(str,bits))+'|'
        assert any(t.startswith('|'+str(m)+' ') and t.endswith(line) for t in report.splitlines()),line
    assert all(k in report for k in ['600/600','0/706','0/18','1/6','884/972','44/837','Actor NO-GO','远端未核'])
    verify(pins,g)
    return pins,exits,links()
def plan(g,stack):
    assert not PLAN.exists() and {p.stem for p in O.iterdir()}==set(EXPECTED)
    render();pins,exits,l=validate(g)
    for p in files():
        assert not p.is_symlink() and pins.setdefault(rel(p),x.sha(p))==x.sha(p)
    verify(pins,g);check(g)
    assert not set(l)-set(pins)-FUTURE
    x.write(PLAN,dict(pins=pins,retired_by_role=exits,links=l,seconds=120,prior_status=PRIOR,**BASE,**x.identity()))
    print('planned',len(pins),len(l),x.sha(PLAN))
def ledger(p,hashes):
    with p.open('x') as h:
        for name,digest in sorted(hashes.items()):h.write(digest+'  '+name+'\n')
        h.flush();os.fsync(h.fileno())
    subprocess.run(['sha256sum','--quiet','-c',str(p)],cwd=x.ROOT,timeout=45,check=True)
def seal(g,stack):
    q=x.read(PLAN);prior,exits,l=validate(g)
    assert exits==q['retired_by_role'] and l==q['links']
    exits['CLOSE_PLAN']=retired(q);pins=q['pins'];assert all(pins[k]==v for k,v in prior.items())
    verify(pins,g);assert set(map(rel,files()))-set(pins)=={rel(PLAN)}
    old=STATUS.read_bytes();assert hashlib.sha256(old).hexdigest()==q['prior_status']==PRIOR
    head=datetime.datetime.now().strftime('%Y-%m-%d %H:%M ')+ENTRY;version=head.encode()+old
    with (O/'STATUS_ENTRY.md').open('x') as h:h.write(head)
    for p in [PLAN,O/'STATUS_ENTRY.md']:pins[rel(p)]=x.sha(p)
    check(g);ledger(O/'SHA256.txt',pins)
    a=get('INDEPENDENT');v=get('RESULT')
    used=sum(p.stat().st_size for p in files())+len(head.encode())
    assert used+len(version)+65536<get('REGISTRATION')['limits']['bytes']==32*2**20
    gpu=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True,timeout=12).split()
    check(g);services()
    ack=dict(status='LOCAL_READBACK_PASS',decision='NO-GO',files=len(pins),links=len(l),audit=a['status'],
        retired_by_role=exits,retired=sorted([list(row) for row in set(map(tuple,exits.values()))]),
        status_before=PRIOR,status_after=hashlib.sha256(version).hexdigest(),bytes_before_receipt=used,budget=32*2**20,
        sha256_list=x.sha(O/'SHA256.txt'),report_sha=x.sha(REPORT),matrix_sha=EXPECTED['STEPS'],figure_sha=x.sha(O/'motion.png'),
        result=EXPECTED['RESULT'],independent=EXPECTED['INDEPENDENT'],windows=2214,train_episodes=648,raw_steps_per_route=a['steps'],
        tail=5,reconstruction=a['summary']['groups']['rear']['geo'],gate=a['summary']['gate'],gate_scope='OFFLINE_RECONSTRUCTION_ONLY',
        case_error_mm=a['case_error_mm'],step_error_mm=a['step_error_mm'],contact_error_mm=a['contact_error_mm'],static_per_route=a['static_forward'],gpu=dict(uuid=v['gpu_uuid'],peak_bytes=v['peak_bytes'],own_remaining=str(v['pid']) in gpu),
        resources=g.stats(),**BASE,**x.identity())
    assert not ack['gpu']['own_remaining']
    x.write(O/'LOCAL_READBACK.json',ack);assert get('LOCAL_READBACK')==ack
    ledger(O/'RECEIPT.sha256',{rel(p):x.sha(p) for p in (O/'LOCAL_READBACK.json',O/'SHA256.txt')})
    assert all((x.ROOT/k).is_file() for k in l)
    tmp=O/'STATUS.tmp'
    with tmp.open('xb') as h:h.write(version);h.flush();os.fsync(h.fileno())
    assert x.sha(tmp)==ack['status_after'] and x.sha(STATUS)==PRIOR
    g.check(True);assert time.monotonic()-g.start<120 and not (O/'STOP').exists()
    os.replace(tmp,STATUS);assert STATUS.read_bytes()==version
    print('sealed',len(pins),len(l),used,x.sha(O/'RECEIPT.sha256'),x.sha(STATUS))
if __name__=='__main__':run(dict(plan=plan,seal=seal)[sys.argv[1]])
