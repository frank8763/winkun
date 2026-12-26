"""T1149. Validate raw provenance and identities, illustrate the five registered rows, and close locally."""
import datetime,hashlib,os,re,sys,subprocess,time
from t1149_io import x,R,D,E,O,BASE,REG,STATUS,PRIOR,run,check,get,retired,verify,rel,services
REPORT=D/'T1149_TAIL_REPORT.md';PLAN=O/'CLOSE_PLAN.json'
ENTRY="**T1149 六帧运动补偿未过，独审一致。临界后碰及时且误差不超过一步由 3/5 降至 2/5，只换实测车姿为 4/5，只换真实行人为 2/5，双换 5/5。Actor NO-GO。** [报告](day_20261206/global_static_fixed_panel/T1149_TAIL_REPORT.md) · [协议](day_20261206/global_static_fixed_panel/T1149_TAIL_PROTOCOL.md) · [登记与原始路径](../runs/t817_direction_control/t1149_tail/REGISTRATION.json) · [临界图](../runs/t817_direction_control/t1149_tail/tail.png) · [逐窗](../runs/t817_direction_control/t1149_tail/CASES.json) · [结果](../runs/t817_direction_control/t1149_tail/RESULT.json) · [独审](../runs/t817_direction_control/t1149_tail/INDEPENDENT.json) · [读回](../runs/t817_direction_control/t1149_tail/LOCAL_READBACK.json) · [收据](../runs/t817_direction_control/t1149_tail/RECEIPT.sha256)\n\n仅已见 T1097 TRAIN。两起点 k=6 第 299 步提前终止 2 例、第 300 步完整 3 例。补偿漏掉 F0001-V1 B5、B6、B7，车身外推项 +0.354 至 +0.724 mm。B6 单换车姿仍有 +0.261 mm。两起点其余 13 个无碰窗误报由 10 降至 2，但全体由 10/706 增至 11/706。18 条均失守后方 50 mm。全体后碰及时且误差不超过一步由 475/600 降至 460/600。双换实测仍有 27/600 截止未报。真值替换只供事后解释。完整开发后碰仍为 1/6，Q 884/972，44/837 超距，同拍支持、方向和工程门未全过。零新增物理、查询、辅助拟合、优化器和真实 Actor 更新，闭环收益未测。远端未核。\n\n下一候选先查 T1132–35、T1140、T1145 及此后登记。只在 TRAIN 核明双换仍未报的原生接触时序，再把行人固定时的车身误差按纵移、横移和偏航分解，保留 B6、全体分支和阴性误报。不得用真实未来作输入。下一项未登记、未启动。不重复发 T1149。\n\n"
EXPECTED={
 'REGISTRATION':'ee89e9fce21253c8536f1caae847a4af2b6fc0b4ce723ebf7177db46af782704',
 'START':'422c90fdbc1c9bce8207b8caa021828a30d10bc55e9462a109f4098d365adf2d',
 'VISIBLE':'d46dfff157d2ec8588917d07373ae564c2707c2fe877986e7cb0351db2832328',
 'CASES':'b7a804a5a5d29783fc08ca222c016dd3239fda9072e3ea5ba78e2bcc600a9bff',
 'RESULT':'89bb55737fd5cdf541e5f29c4873208d2c7fe3cff611002227f1809b87b4c1ec',
 'AUDIT_START':'8f69c80a7fbcdbe24758b6be5485e54a4346848cba5d826fec12d5901fb74ec2',
 'INDEPENDENT':'de2b663fd74a975031d439d4625e6b570eaf0e364bb873c45e9e876854858580'}
def figure(rows,ids):
    return {k:dict(actual=rows[k]['n'],forecast={t:[rows[k]['pred'][t][i] for i in (0,2)] for t in 'ABPVJ'}) for k in ids}
def render():
    from PIL import Image,ImageDraw,ImageFont
    from importlib.util import find_spec
    from pathlib import Path
    data=figure(get('CASES'),get('INDEPENDENT')['summary']['tail'])
    x.write(O/'FIGURE.json',dict(source=EXPECTED['CASES'],fields=['first_contact_step_or_zero','gap_at_true_contact_mm'],cases=data))
    root=Path(find_spec('matplotlib').origin).parent/'mpl-data/fonts/ttf'
    scale=2
    im=Image.new('RGB',(1660*scale,920*scale),'white');pen=ImageDraw.Draw(im)
    ink='#152f40';gray='#455e6c';grid='#d6dfe3'
    palette={'A':'#636a82','B':'#bc4712','P':'#3675b3','V':'#068074','J':'#292b40'}
    def txt(xx,yy,string,sz,fill=ink,bold=False,anc='lm'):
        f=ImageFont.truetype(str(root/('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf')),sz*scale)
        box=pen.textbbox((xx*scale,yy*scale),string,font=f,anchor=anc)
        assert 0<=box[0]<box[2]<=im.width and 0<=box[1]<box[3]<=im.height
        pen.text((xx*scale,yy*scale),string,font=f,anchor=anc,fill=fill)
    def rect(x0,y0,x1,y1,c):pen.rectangle([int(n*scale) for n in (x0,y0,x1,y1)],fill=c)
    def dot(x0,y0,r,c):pen.ellipse([int(n*scale) for n in (x0-r,y0-r,x0+r,y0+r)],fill=c)
    def axis(z):return 535+630*z
    txt(49,46,'Rear contact at the edge of the 600 ms window',36,ink,True)
    txt(1608,47,'TRAIN   /   2 starts, 5 events',22,gray,True,'rm')
    txt(50,99,'A and B use six past and current scans. P, V and J replace estimated motion with recorded values for diagnosis.',23,gray)
    for j,(p,desc) in enumerate(zip('ABPVJ',['Relative motion','Ego compensation','True pedestrian','Recorded vehicle','Both recorded'])):
        xx=[50,333,681,999,1358][j]
        dot(xx+7,157,7,palette[p]);txt(xx+26,157,p,22,palette[p],True);txt(xx+54,157,desc,21)
    rect(50,194,1608,195,grid)
    txt(50,232,'Start / arm',21,ink,True);txt(280,232,'Estimated gap at the true contact step (mm)',21,ink,True)
    txt(1100,232,'First contact step from the decision',21,ink,True)
    for i in range(5):
        if i%2==0:rect(48,301+100*i,1610,399+100*i,'#f3f7f8')
    for j in range(-2,5):
        x0=axis(j/5)
        rect(x0,300,x0+(2 if j==0 else 1),800,ink if j==0 else grid)
        txt(x0,276,'0' if not j else f'{j/5:+.1f}',19,gray,j==0,'mm')
    for j,p in enumerate(['True','A','B','P','V','J']):
        txt(1133+89*j,276,p,20,palette.get(p,ink),True,'mm')
    for i,(k,z) in enumerate(data.items()):
        name,arm=k[6:-2].split('-B')
        yy=350+100*i
        txt(62,yy-13,name,22,ink,True);txt(62,yy+17,'Branch '+arm,19,gray)
        txt(1133,yy,str(z['actual']),23,ink,True,'mm')
        for j,p in enumerate('ABPVJ'):
            t,gap=z['forecast'][p]
            assert -.4<=gap<=.8
            xx=axis(gap);cy=yy+(j-2)*16
            rect(min(xx,535),cy-1,max(xx,535),cy+1,palette[p]);dot(xx,cy,6,palette[p])
            txt(1222+89*j,yy,str(t) if t else '—',23,palette[p],p=='B','mm')
    rect(50,801,1608,802,grid)
    txt(50,842,'Positive gap means predicted separation. Each tick is 2 ms. The decision was made at 1.2 s.',22,gray)
    txt(50,882,'A dash indicates no alarm. V and J stop at the observed contact. A, B and P always forecast 300 steps.',22,gray)
    with (O/'tail.png').open('xb') as out:im.resize((1660,920),Image.Resampling.LANCZOS).save(out,format='PNG')
    with Image.open(O/'tail.png') as view:assert view.size==(1660,920);view.verify()
FUTURE={rel(O/n) for n in ['RECEIPT.sha256','LOCAL_READBACK.json','SHA256.txt']}
def files():
    return sorted(p for p in [*O.rglob('*'),*D.glob('T1149*'),*E.glob('t1149*')] if p.is_file())
def links():
    found=set()
    for folder,body in [(STATUS.parent,ENTRY)]+[(D,p.read_text()) for p in D.glob('T1149*.md')]:
        for k in re.findall(r'\]\(([^)]+)\)',body):
            if k.startswith('https://'):continue
            path=(folder/k).resolve()
            assert path.is_relative_to(x.ROOT) and (path.is_file() or rel(path) in FUTURE),k
            found.add(rel(path))
    return sorted(found)
def validate(g):
    check(g)
    for name,h in EXPECTED.items():assert x.sha(O/(name+'.json'))==h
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
    assert len(pins)==1344 and len(reg['retired_predecessors'])==159
    for pid,ticks in reg['retired_predecessors']:retired(dict(pid=pid,ticks=ticks))
    v=docs['RESULT'];a=docs['INDEPENDENT']
    assert v['start']==EXPECTED['START'] and a['start']==EXPECTED['AUDIT_START']
    for d in [docs['AUDIT_START'],a]:assert d['result']==EXPECTED['RESULT']
    for d in [v,docs['AUDIT_START'],a]:
        assert d['cases']==EXPECTED['CASES'] and d['visible']==EXPECTED['VISIBLE']
    assert a['status']=='PASS_INDEPENDENT_RECONSTRUCTION' and v['status']=='COMPLETE' and a['full_comparison']
    assert x.dumps(a['summary'])==x.dumps(v['summary'])
    assert v['frames']==a['frames']==5454 and v['steps']==a['steps']==530869 and v['peak_bytes']==19909632
    assert v['projections']==reg['limits']['projections']==6642000 and v['fixtures']==9 and a['fixtures']==7
    assert max(a['clock_error'],v['clock_error'])<=1.34e-15 and a['visible_error']<=1e-7 and a['case_error_mm']<=3.45e-12
    s=a['summary'];q=s['groups']
    assert not s['gate'] and s['pass50']==270 and s['unavailable']==0
    assert s['labels']==dict(full=706,rear=600,front=216,censored=692)
    assert s['visible']=={'3':15,'4':84,'5':228,'6':1887}
    assert s['breach']==dict(Ahit=[673,0,561],Bhit=[673,0,539],Aclear=[604,0,1],Bclear=[604,0,2])
    for role,target in [('front',[73,197,691,597,656]),('rear',[163,673,604,216,558])]:
        assert [s['first'][role][k] for k in 'prior hit clear competing unknown'.split()]==target
    for group,stat,expected in [
            ('tail','timely1',[3,2,2,4,5]),('late299','timely1',[0,0,0,1,2]),('late300','timely1',[3,2,2,3,3]),
            ('full','alarm',[10,11,10,1,0]),('sibling_full','alarm',[10,2,2,0,0]),
            ('rear','timely1',[475,460,479,508,573]),('rear','within1',[571,579,584,508,573]),
            ('rear','timely',[481,465,482,508,573]),('rear','late',[118,132,116,0,0]),('rear','alarm',[599,597,598,508,573])]:
        assert [q[group][p][stat] for p in 'ABPVJ']==expected
    assert all(z['n']==13 for z in q['sibling_full'].values())
    rows=get('CASES');ids=s['tail']
    assert get('FIGURE')['cases']==figure(rows,ids) and get('FIGURE')['source']==EXPECTED['CASES']
    assert len(rows)==2214 and len(ids)==5
    for k,alarms in zip(ids,[[0,0,0,299,299],[300,0,300,0,299],[300,0,0,300,300],[300]*5,[300]*5],strict=True):
        assert [rows[k]['pred'][p][0] for p in 'ABPVJ']==alarms
    siblings=[z for k,z in rows.items() if k.endswith(':6') and k[:-5] in {j[:-5] for j in ids}]
    assert len(siblings)==18 and all(not z['pass50'] and 197<=z['first'][1]<=204 for z in siblings)
    assert all(k in REPORT.read_text() for k in ['3/5','2/5','4/5','5/5','475/600','460/600','11/706','1/6','884/972','44/837','Actor NO-GO','远端未核'])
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
        sha256_list=x.sha(O/'SHA256.txt'),report_sha=x.sha(REPORT),figure_sha=x.sha(O/'tail.png'),
        result=EXPECTED['RESULT'],independent=EXPECTED['INDEPENDENT'],windows=2214,train_episodes=648,raw_steps_per_route=a['steps'],
        tail=5,actual299=2,actual300=3,timely_within_one=[3,2,2,4,5],gate=a['summary']['gate'],
        case_error_mm=a['case_error_mm'],visible_error=a['visible_error'],gpu=dict(uuid=v['gpu_uuid'],peak_bytes=v['peak_bytes'],own_remaining=str(v['pid']) in gpu),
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
