"""Check the SHA chain and preserve a verifiable status suffix. No trajectory or fit access."""
import datetime,re,shutil
from t1157_io import x,E,O,D,P,STATUS,PRIOR,BASE,os,time,hashlib,subprocess,rel,run,get,check,verify,retired,locks,services,write,put
from t1093_gpu import smi,UUID
REPORT=D/'T1157_CROSSING_REPORT.md'
ENTRY="**T1157 合成预警全流程独审通过。两组同历史反例中，后人未来变速可令后碰提前 100 步、整窗安全或转前碰。Actor NO-GO。** [协议](day_20261206/global_static_fixed_panel/T1157_CROSSING_PROTOCOL.md) · [报告](day_20261206/global_static_fixed_panel/T1157_CROSSING_REPORT.md) · [登记](../runs/t817_direction_control/t1157_crossing/REGISTRATION.json) · [逐窗](../runs/t817_direction_control/t1157_crossing/CASES.json) · [结果](../runs/t817_direction_control/t1157_crossing/RESULT.json) · [独审](../runs/t817_direction_control/t1157_crossing/INDEPENDENT.json) · [读回](../runs/t817_direction_control/t1157_crossing/LOCAL_READBACK.json) · [收据](../runs/t817_direction_control/t1157_crossing/RECEIPT.sha256)\n\n仅合成 18 场景及反射 36 窗。前后首报路径、缺测、删失、竞争和截止均有解析对照。late100 后方第 132 步首破，到下一帧后只剩 64 ms。race 后方第 98 步先破，swap 前方第 101 步先破。swap 两向虽报准前碰时刻，却先误报后碰。不同未来由人工指定，未验证真实场景存在这种突变。T1151–55 作废不变，T1150 仍为最近有效事后重建。开发后碰 1/6、Q 884/972、44/837 超距，支持与方向等门未全过。零真实行、物理、策略查询、拟合或 Actor 更新，闭环未测。远端未核。\n\n下一块先查本轮收据与最新登记。建议仅核锁定 Stage 场景生成和观测源码，判定真实后人速度是否能在决策后独立变化、哪些变量决策前可知，再决定是否需要首破时间范围。禁止以隐藏参数做输入，不重发事故批次或本轮，不解码旧轨迹。下轮未登记。\n\n"
def ledger(p,entries):
    put(p,''.join(h+'  '+k+'\n' for k,h in sorted(entries.items())).encode())
    subprocess.run(['sha256sum','--quiet','-c',str(p)],cwd=x.ROOT,check=True,timeout=45)
def seal(g,stack):
    locks(stack)
    roles='REGISTRATION INPUT_START INPUTS START FROZEN RESULT AUDIT_START CASES INDEPENDENT'.split()
    arrays='OBS FUTURE FORECAST SCORED'.split()
    files=[O/(n+'.json') for n in roles]+[O/(n+'.npz') for n in arrays]
    assert set(O.iterdir())==set(files) and all(p.resolve()==p for p in files)
    h={p.stem:x.sha(p) for p in files}
    assert h['INDEPENDENT']=='efab839c57c7a241feb4f0561d287f64a040c7346e19e8ca81e41912dd6b53af'
    assert h['RESULT']=='405d30cd4347becb496de12b33a16a2ddb497225c15dfa9aedb35717bfec0058'
    rows=[get(k) for k in roles]
    reg,in0,inp,start,freeze,res,au0,case,a=rows
    exits={k:retired(row) for k,row in zip(roles,rows)}
    assert len(set(map(tuple,exits.values())))==4 and exits['RESULT']==exits['FROZEN']==au0['primary_retired']
    assert exits['CASES']==exits['INDEPENDENT']
    assert all(row['cpu']==[14] and all(row[k]==v for k,v in BASE.items()) for row in rows)
    assert all(t['wall_ns']<u['wall_ns'] for t,u in zip(rows,rows[1:]))
    assert len(reg['retired_predecessors'])==187 and len(reg['pins'])==50 and reg['prior_status']==PRIOR
    assert reg['windows']==36 and reg['split']=='SYNTHETIC_ONLY' and reg['bytes']==16*2**20
    for b,e in [('INPUT_START','INPUTS'),('START','RESULT'),('AUDIT_START','INDEPENDENT')]:
        z=get(e)
        assert z['start']==h[b] and exits[b]==exits[e]
        assert (z['wall_ns']-get(b)['wall_ns'])/1e9<150 and z['resources']['elapsed_s']<150
    assert all(z['reg']==h['REGISTRATION'] for z in (in0,inp,start,res,au0,case,a))
    assert inp['obs']['sha256']==h['OBS'] and inp['future']==h['FUTURE']
    assert start['inputs']==au0['inputs']==a['inputs']==h['INPUTS']
    assert freeze['prediction']==res['prediction']==h['FORECAST'] and freeze['start']==h['START']
    assert res['scored']==h['SCORED'] and res['frozen']==au0['frozen']==a['frozen']==h['FROZEN']
    assert au0['result']==a['result']==h['RESULT'] and a['cases']==h['CASES']
    assert res['status']=='SYNTHETIC_PRIMARY_ONLY' and a['status']=='PASS_ANALYTIC_SYNTHETIC_ONLY'
    assert res['summary']==a['summary']==dict(labels=[8,10,16,2],eligible=[34,34],predicted_contact=[10,20],
        predicted_breach=[12,22],wrong_clock_changes=[10,22],safe=4,timing=[46,4,0,4,2,16])
    assert a['identical_history_pairs']==8 and len(case['rows'])==36 and sum(a['compared'].values())==156672
    assert a['max_abs']['gaps']<=.01 and a['max_abs']['actual']<=1e-8 and a['max_abs']['history']==0
    assert res['gpu_uuid']==UUID and res['gpu_checks']==4 and res['peak_bytes']>0
    assert not set(smi('compute-apps=pid').split()).intersection(str(v['pid']) for v in rows)
    for b in (0,1):
        c={d['name']:d for d in case['rows'][b::2]}
        assert c['R299']['first_below50']==[-3,198] and c['late100']['first_below50']==[-3,132]
        assert c['late100']['delay_steps']==[None,100] and c['slow']['safe']
        assert c['race']['first_below50']==[101,98] and c['swap']['first_below50']==[101,148]
        assert c['race']['event']==2 and c['swap']['event']==1
        assert c['swap']['alarm'][1][0]<c['swap']['alarm'][0][0]==c['swap']['visible_steps']
    old=STATUS.read_bytes();assert hashlib.sha256(old).hexdigest()==PRIOR
    head=(datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y-%m-%d %H:%M ')+ENTRY).encode()
    version=head+old;put(O/'STATUS_ENTRY.md',head)
    code=[*E.glob('t1157_*.py'),*D.glob('T1157_*.md')]
    assert len(code)==7 and P in code and REPORT in code
    pins=dict(reg['pins'])
    for p in [*code,*files,O/'STATUS_ENTRY.md']:
        assert p.resolve()==p and pins.setdefault(rel(p),x.sha(p))==x.sha(p)
    verify(g,pins)
    links=set()
    for base,s in [(D,REPORT.read_text()),(D,P.read_text()),(STATUS.parent,head.decode())]:
        for name in re.findall(r'\]\(([^)]+)\)',s):
            if name.startswith('https://'):continue
            p=(base/name).resolve()
            assert rel(p) in pins or p in [O/'LOCAL_READBACK.json',O/'RECEIPT.sha256'],name
            links.add(rel(p))
    ledger(O/'SHA256.txt',pins)
    used=sum(p.stat().st_size for p in [*code,*O.iterdir()])+len(version)
    assert used+65536<reg['bytes'] and shutil.disk_usage(x.ROOT).free>40*2**30
    check(g);services()
    ack=dict(status='LOCAL_READBACK_PASS_SYNTHETIC_ONLY',audit=a['status'],decision='NO-GO',
        scope='analytic synthetic intersections only',last_valid_real_reconstruction='T1150',
        real_replay_authorized=False,files=len(pins),links=sorted(links),retired_by_role=exits,
        retired_predecessors=reg['retired_predecessors'],status_before=PRIOR,status_after=hashlib.sha256(version).hexdigest(),
        budget=reg['bytes'],bytes_with_status_before_receipt=used,registration=h['REGISTRATION'],report_sha=x.sha(REPORT),
        result=h['RESULT'],independent=h['INDEPENDENT'],cases=h['CASES'],sha256_list=x.sha(O/'SHA256.txt'),
        gpu=dict(uuid=UUID,own_remaining=False),summary=a['summary'],resources=g.stats(),**BASE,**x.identity())
    write('LOCAL_READBACK',ack)
    ledger(O/'RECEIPT.sha256',{rel(p):x.sha(p) for p in [O/'LOCAL_READBACK.json',O/'SHA256.txt']})
    assert all((x.ROOT/k).is_file() for k in links)
    tmp=O/'STATUS.tmp';put(tmp,version)
    actual=sum(p.stat().st_size for p in [*code,*O.iterdir()])
    assert actual<reg['bytes'] and x.sha(tmp)==ack['status_after'] and x.sha(STATUS)==PRIOR
    services();g.check(True);assert time.monotonic()-g.start<150 and not (O/'STOP').exists()
    os.replace(tmp,STATUS);assert STATUS.read_bytes()==version
    print('sealed',len(pins),len(links),actual,x.sha(O/'RECEIPT.sha256'),x.sha(STATUS))
if __name__=='__main__':run(seal)
