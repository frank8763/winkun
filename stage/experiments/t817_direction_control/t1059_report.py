"""One-time text, graphic, and hash readback after sealed six-component comparison."""
import io,os,fcntl,sys,tempfile,math,re
from pathlib import Path
import numpy as np
import t1059_audit as q
from t1059_audit import H,REG,AUTH,OUT,guard,workers,_sha,_retired,read,write,t,R,ROOT,D,confirm
PAPER=R/'t1059_paper'
def mm(x):return 'NA' if x is None else f'{x:.3f}'
def cases(v):return '、'.join(f'L{i:02d}' for i in sorted(v)) or '无'
def audit():
    guard()
    assert workers._resources()[0]==workers.CORES
    info=[]
    for d,auth,n in [(H,REG,58),(OUT,AUTH,40)]:
        reg=read(auth);assert _retired(reg['service_pid'],reg['service_ticks'])
        assert not list(d.rglob('FAIL*')) and not (d/'STOP').exists()
        starts=list(d.rglob('START.json'));assert len(starts)==n
        for f in starts:
            x=read(f);assert _retired(x['pid'],x['ticks']) and read(f.parent/'END.json')['state']=='PASS' and x['auth']==_sha(auth)
        p=d/'LOCAL_READBACK.json';t.check_receipt(p)
        data=read(p);files={ROOT/r['path'] for r in data['members']}
        assert all(f in files for f in d.rglob('*') if f.is_file() and f!=p)
        assert data['bytes']+p.stat().st_size<reg['bytes_max']
        info.append(dict(sha=_sha(p),n=len(data['members']),bytes=data['bytes'],retired=n,service_pid=reg['service_pid'],ticks=reg['service_ticks']))
    assert info[0]['sha']==read(AUTH)['physical_receipt']['sha256']
    assert (OUT/'forecast/END.json').stat().st_mtime_ns<(OUT/'read/START.json').stat().st_mtime_ns
    assert _sha(OUT/'FORECAST.json')==read(OUT/'forecast/RESULT.json')['sha']
    x=read(OUT/'matrix/RESULT.json');z=read(OUT/'scalar/RESULT.json');c=read(OUT/'check/RESULT.json')
    for k,v in z.items():
        if k=='compare':
            for tag,part in v.items():confirm(part,x[k][tag])
        else:confirm(v,x[k])
    assert c['state']=='AUDIT_PASS' and not c['actor_updates']
    assert c['gates']==q.cross.gates(x['cross'],x['compare']) and c['strict']==all(c['gates'].values())
    return info,x,c

def frac(x,y):return f'{x}/{y}' if y else '—'
def pair(vals):return ' / '.join(mm(1000*v) for v in vals)
def code(z):return ('∅','U','A','UA')[int(z[0])+2*int(z[1])]
def slots(u):return '；'.join(frac(k,n)+f'，误放 {b}' for k,n,b in zip(u['keep'],u['safe'],u['false']))
def sgn(y):return 1 if y>1e-9 else -1 if y< -1e-9 else 0

def prior():
    f=q.STORED;ck=read(f/'CHECK.json')
    assert ck['state']=='PASS' and _retired(ck['pid'],ck['ticks'])
    t.check_receipt(f/'LOCAL_READBACK.json')
    assert _sha(f/'LOCAL_READBACK.json')=='ffddc3e8174ab6ebf1dfeba8cf1e4caffd9ceca5916e7877ac7c73c4ea19e044'
    v,w=[read(f/(k+'.json')) for k in ['vector','scalar']]
    for z in [v,w]:
        j=z['process'];assert _retired(j['pid'],j['ticks'])
    confirm(v['output'],w['output'])
    cases=[];table=[]
    for h,n in enumerate((1049,1052,1055)):
        guard();rows=read(R/f't{n}_response/read/RESULT.json')
        p=v['output']['folds'][str(h)];true=[];point=[];safe=[];geo=[]
        for i,r in enumerate(rows):
            u,a=r['arms'][3],r['arms'][2];features=v['output']['features'][h*64+i]
            valid=[z['outcome']=='arrival' and min(z['gap'])>=.05 for z in [u,a]]
            assert valid==p['truth'][i]
            true.append(valid)
            z=p['hold'][i];assert features is not None
            forecast=q.predict(features,p['model']);confirm(forecast,z)
            point.append(z['point']);safe.append(z['allow'])
            geo.append([all(features[l][0]>=.05 for l in (0,1,k,k+1)) for k in (2,4)])
            if (n,i) in [(1055,43),(1055,47),(1049,63)]:
                cases.append(dict(batch=n,i=i,truth=valid,observed=[min(u['gap']),min(a['gap'])],history=min(u['pre']),**z))
        def counts(m):
            ok=np.array(true);pred=np.array(m)
            return dict(positive=ok.sum(0).tolist(),keep=(ok&pred).sum(0).tolist(),false=(~ok&pred).sum(0).tolist())
        assert ck['counts'][str(h)]==counts(safe)
        table.append(dict(batch=n,geometry=counts(geo),point=counts(point),allow=counts(safe)))
    return dict(cases=sorted(cases,key=lambda z:z['i']),table=table,check=ck)

def diagnose(rows,pred,feat,summary,cards,measured=True):
    # Check all new test cases including false rejections. Only inputs through 3.6 s entered the model.
    data=[];issues=[];velocity=[];pairs={};failure=[]
    components=['历史前','历史后','U未来前','U未来后','A未来前','A未来后']
    for i,row in enumerate(rows):
        guard();p=pred['split'][i];f=feat[i]['primary']['trajectory']
        u,a=row['arms'][3:1:-1];real=[u['clear'],a['clear']];vals=[min(u['gap']),min(a['gap'])]
        c=cards[f'L{i:02d}']
        if measured:
            ep=q.old.loc(i,3);done=read(ep/'DONE.json')
            b=np.frombuffer(q._unpack(ep,done,'physics.f64',136),'<f8').reshape(-1,17)
            with np.load(ep/'trace.npz',allow_pickle=False) as npz:
                x=npz['states'][:19]
                assert q.hashlib.sha256(x.tobytes()).hexdigest()==feat[i]['primary']['obs19']
            for person,start,idx in [(0,250,7),(1,500,9)]:
                for t0,sl in [(start-100,0),(start,1)]:
                    actual=math.dist(b[t0-1,idx:idx+2],b[t0+99,idx:idx+2])/.2
                    target=abs(c['paths'][person][sl][-1]);assert abs(actual-target)<1e-9
                    if f is not None:
                        velocity.append(dict(i=i,j=person,k=sl,v=actual,estimate=f[person][5+sl]))
        mask=p['allow'];rank=min(a['gap'])-min(u['gap'])
        d=dict(i=i,real=real,allow=mask,gaps=vals,rank=rank,old=[v['adaptive'] for v in pred['controls'][i]],
               lower=p.get('lower'),estimate=p['joint'],side=row['side'],pred_delta=None if f is None else p['joint'][1]-p['joint'][0])
        data.append(d)
        if f is None:continue
        for j,arm in enumerate([u,a]):
            seq=[0,1,2+j*2,3+j*2]
            if arm['future'] is None:continue
            raw=arm['pre']+arm['future']
            actual=int(np.argmin(raw));low=[p['components'][k]-p['margin'][k] for k in seq]
            limiting=int(np.argmin(low))
            assert abs(min(raw)-vals[j])<1.e-12
            assert mask[j]==(min(low)>=.05)
            if real[j]!=mask[j]:
                at=actual if mask[j] else limiting
                k=seq[at]
                issues.append(dict(i=i,arm='UA'[j],kind='误放' if mask[j] else '漏保',contact=arm['contact'],
                    measured=components[seq[actual]],limiter=components[seq[limiting]],explained=components[k],
                    minimum=vals[j],y=raw[at],proxy=f[k][0],mean=p['components'][k],margin=p['margin'][k],lo=low[at]))
        if sgn(rank)!=sgn(d['pred_delta']):failure.append(i)
    for kind,edges in [('rear',[(0,1),(2,3)]),('front',[(0,2),(1,3)]),('joint',[(0,3)]),('opposed',[(1,2)])]:
        arr=[]
        for r in range(8):
            for k,l in edges:
                for s in range(2):
                    i=8*r+2*k+s;j=8*r+2*l+s;x,y=data[i],data[j]
                    hi=[x['real'],y['real']];predicted=[x['allow'],y['allow']]
                    typ='other'
                    if sum(hi[0])==sum(hi[1])==1:typ='swap' if hi[0]!=hi[1] else 'stable'
                    arr.append(dict(i=i,j=j,layout=r,condition=typ,right=hi==predicted,
                       ranking=sgn(x['rank'])*sgn(y['rank']),true=hi,forecast=predicted))
        pairs[kind]=arr
        for tag in ['swap','stable']:
            vals=summary['pairs'][kind][tag]
            assert vals['pairs']==[[v['i'],v['j']] for v in arr if v['condition']==tag]
            assert vals['correct']['allow']==[[v['i'],v['j']] for v in arr if v['condition']==tag and v['right']]
    speeds=[]
    if measured:
        for j in (0,1):
            pre=[z for z in velocity if z['j']==j and z['k']==0];post=[z for z in velocity if z['j']==j and z['k']==1]
            err=[abs(z['estimate']-z['v'])*1000 for z in post]
            speeds.append(dict(n=len(post),mae=math.fsum(err)/len(err) if err else None,
                  correct=sum((a['estimate']-b['estimate'])*(a['v']-b['v'])>0 for a,b in zip(pre,post))))
    return dict(data=data,errors=issues,pairs=pairs,speeds=speeds,direction_errors=failure,measured=velocity)

def plot(A,diag):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.colors import ListedColormap
    fig=plt.figure(figsize=(13.2,7.05),facecolor='white')
    fg='#193548';dark='#31495c';red='#b33830';muted='#596e7f'
    fig.text(.046,.927,'Which drive intervention clears 50 mm?',size=18,weight='bold',color=fg)
    fig.text(.046,.875,'Eight held-out crossing layouts  /  64 starts  /  U resumes nominal drive, A reduces drive  /  no policy updates',size=11,color=muted)
    palette=['#e5eaf0','#285575','#b46029','#0f7b72'];txt=['–','U','A','UA']
    for left,field,title in [(.059,'real','A   Measured qualification'),(.378,'allow','B   Predicted permission')]:
        ax=fig.add_axes([left,.229,.268,.535])
        arr=np.array([d[field] for d in diag['data']]).reshape(8,4,2,2).transpose(0,2,1,3).reshape(8,8,2)
        color=arr[:,:,0].astype(int)+2*arr[:,:,1]
        ax.imshow(color,aspect='auto',cmap=ListedColormap(palette),vmin=0,vmax=3)
        for i in range(8):
            for j in range(8):
                x=diag['data'][i*8+j//4+2*(j%4)]
                ax.text(j,i,txt[color[i,j]],ha='center',va='center',fontsize=9.5,weight='bold',color=fg if color[i,j]==0 else 'white')
                if field=='allow' and x['allow']!=x['real']:
                    ax.add_patch(Rectangle((j-.46,i-.46),.92,.92,edgecolor='#fa413c',lw=2.25,fill=False,zorder=5))
        ax.set_yticks(range(8),[f'F{i}' for i in range(8)])
        ax.set_xticks(range(8),['SS','SF','FS','FF']*2)
        ax.set_xticks(np.arange(.5,7.5,1),minor=True);ax.set_yticks(np.arange(.5,7.5,1),minor=True)
        ax.grid(which='minor',color='white',lw=.75);ax.axvline(3.5,color='white',lw=3.5)
        ax.tick_params(which='both',length=0,pad=5,labelsize=9,colors=dark)
        for sp in ax.spines.values():sp.set_visible(False)
        for x,label in [(.25,'Positive side'),(.75,'Mirrored side')]:
            ax.text(x,-.15,label,ha='center',transform=ax.transAxes,size=10,color=dark)
        ax.set_title(title,loc='left',fontsize=12,color=fg,weight='bold',pad=12)
    ax=fig.add_axes([.723,.229,.243,.535]);ax.set_title('C   Safe actions retained',loc='left',fontsize=12,color=fg,weight='bold',pad=12)
    ax.axvline(90,color=muted,ls='--',lw=1)
    for j,name in enumerate(['adaptive','geometry','point','allow']):
        d=A['cross']['groups'][name]['all']
        for t in (0,1):
            n,k,w=d['safe'][t],d['keep'][t],d['false'][t];value=100*k/n if n else 0
            y=9-2.5*j-.87*t
            ax.barh(y,value,height=.64,color=palette[1+t])
            ax.text(-3,y,'UA'[t],ha='right',va='center',color=dark,size=9)
            ax.text(104,y,f'{frac(k,n)}  ·  {w}',ha='left',va='center',color=red if w else fg,size=9,weight='bold' if w else 'normal')
        ax.text(0,9.62-2.5*j,['Previous margin','Geometry only','Six estimates','Six lower bounds'][j],color=fg,size=10,weight='bold')
    ax.set_ylim(-.08,10.12);ax.set_xlim(0,152);ax.set_yticks([]);ax.set_xticks([0,50,90],['0','50','90%'])
    ax.tick_params(length=0,colors=muted,pad=6)
    for sp in ax.spines.values():sp.set_visible(False)
    fig.text(.717,.149,'Labels show kept / safe  ·  false permits',color=muted,size=9.5)
    fig.text(.046,.074,'Columns give front then rear speed (S slow, F fast).  A dash means neither action qualifies.  Red borders mark any mismatch.',color=dark,size=10)
    fig.text(.046,.035,'Each row is one independent layout.  Mirrors and the four speed combinations within a row are paired observations.',color=muted,size=9.5)
    buf=io.BytesIO();fig.savefig(buf,dpi=180,format='png');plt.close(fig);return buf.getvalue()

def article(old,A,C,diag):
    cross=A['cross'];m=cross['groups'];pairing=cross['pairs'];cmp=A['compare'];rank=cmp['pairs']['rear']
    def hit(axis,k='allow',mode='swap'):
        v=pairing[axis][mode]
        return frac(len(v['correct'][k]),len(v['pairs']))
    def keep(z,j):return frac(z['keep'][j],z['safe'][j])
    def stat(z):return f"{keep(z,0)} | {z['false'][0]} | {keep(z,1)} | {z['false'][1]} | {z['exact']}/{z['n']}"
    def comb(z):return f"{frac(z['keep'][0],z['positive'][0])}、{frac(z['keep'][1],z['positive'][1])}（误放 {z['false'][0]}、{z['false'][1]}）"
    def direction(p,k):return f"{frac(p[k]['reverse_both'],p['reverse'])} | {frac(p[k]['same_both'],p['same'])} | {mm(p[k]['rmse'])}"
    names=dict(rear='只改后人',front='只改前人',joint='同改，慢慢到快快',opposed='对改，慢快到快慢')
    methods=dict(adaptive='旧动态',raw='旧点预测',geometry='纯几何',point='分项点预测',allow='分项下界')
    group=dict(all='全部',positive='正侧',negative='镜像侧',slower='后人减速',faster='后人加速',onlyU='仅 U 达标',onlyA='仅 A 达标',both='两臂达标',neither='两臂均未达标')
    target=m['allow']['all'];prior=m['adaptive']['all']
    s=pairing['rear']['swap'];n=len(s['pairs']);fam=len(s['layouts']);inter=cmp['bootstrap']['bounds']
    interval='['+', '.join(mm(z) for z in inter)+']' if inter is not None else 'NA'
    p=A['physical'];g=C['gates'];errors=[z for z in diag['errors'] if z['kind']=='误放']
    assert len(errors)==sum(target['false'])
    label='通过' if C['strict'] else '未通过'
    t0=['# T1057–T1059　净空下界与唯一达标动作互换',
        '',f"**独立数值复核通过，联合科学门槛{label}。** Actor 更新为 0。以下均为固定干预和离线预测。预测没有控制车辆，无法由此推断训练后闭环收益。",'',
        f"三批轮留时，L43、L47、L63 三例的许可集合全部正确。独立批 U、A 分别保留 {slots(target)}。只改变后人速度时，唯一达标动作互换 {n} 对，涉及 {fam} 个布局，严格双中 {hit('rear')}。空分母用 — 表示，不能算通过。",'',
        '[预登记协议](T1058_FACTOR_PROTOCOL.md) · [文献与本地反例](T1058_FACTOR_SOURCES.md) · [英文稿](T1059_PAPER_NOTE.md) · [逐例图](T1059_SWAP.png)',
        '','![实测与预测的许可集合](T1059_SWAP.png)','',
        '每行一个独立布局。两侧各四列，顺序为前慢后慢、前慢后快、前快后慢、前快后快。红框表示许可集合不等于实测达标集合。图中横条右侧依次为保留数/达标数、误放数。','',
        '## 1　旧批留一核查','',
        '每次用另两批拟合历史和两臂未来的前、后人净空残差与留量。右列两项分别为 U、A。单位为 mm。三批参与了方法设计，只作开发诊断。','',
        '| 批次和起点 | 历史实测最小值 | U / A 实测 | 点预测 | 扣留量后 | 应许可 | 实际许可 |','|---|---:|---:|---:|---:|---|---|']
    for x in old['cases']:
        t0.append(f"| T{x['batch']} L{x['i']} | {mm(1000*x['history'])} | {pair(x['observed'])} | {pair(x['joint'])} | {pair(x['lower'])} | {code(x['truth'])} | {code(x['allow'])} |")
    t0+=['','L43 的 U 发生前碰，A 的未来前人距离不足。L47 的 A 在后人处刚好低于门槛，点预测会误放，扣留量挡住 A 并保留 U。旧批 L63 两臂都在未来后人处不足。其历史实测达标，模型却把历史也估为不足，正确双拒仍有错误归因。','',
        '| 整批留出 | 纯几何 U、A | 分项点预测 U、A | 分项下界 U、A |','|---|---|---|---|']
    for x in old['table']:t0.append(f"| T{x['batch']} | {comb(x['geometry'])} | {comb(x['point'])} | {comb(x['allow'])} |")
    t0+=['','六个下界分别对应共享历史前后人、U 未来前后人及 A 未来前后人。先用 19 帧 270° 激光与本车状态对齐、估计横穿轨迹，再对名义匀速几何的偏差做分项岭回归。每项按训练内部整布局留一的单侧残差设置留量。未来残差只用到达臂拟合，所有终止都纳入测试。预测没有使用行人身份或真实速度。','',
        '## 2　独立压力批的许可与物理结局','',
        '同一冻结策略前缀上，U 在 3.6 秒恢复原驱动，A 再减驱至 6 秒。只有到达且三人全程最小净空均不低于 50 mm 才算达标。许可只比较 U、A，唯一达标限于这两项。完全匹配要求允许集合和实测集合精确相等。','',
        '| 方法 | U 保留 | U 误放 | A 保留 | A 误放 | 完全匹配 |','|---|---:|---:|---:|---:|---:|']
    for k in ['raw','adaptive','geometry','point','allow']:t0.append(f"| {methods[k]} | {stat(m[k]['all'])} |")
    t0+=['','| 分项下界分组 | U 保留 | U 误放 | A 保留 | A 误放 | 完全匹配 |','|---|---:|---:|---:|---:|---:|']
    for k,name in group.items():t0.append(f"| {name} | {stat(m['allow'][k])} |")
    t0+=['','| 臂 | 到达 | 达标 | 前碰 | 后碰 | 超时 | 越界 | 物理步 |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,k in zip(['C 原控制','B 较晚干预','A 减驱','U 恢复'],['center','base','advance','unbraked']):
        z=p['by_arm'][k];t0.append(f"| {name} | {z['arrival']} | {z['clear']} | {z['front']} | {z['rear']} | {z['timeout']} | {z['boundary']} | {z['steps']} |")
    t0+=['',f"C 的 {p['rear_n']} 次后碰中，A、U 分别有 {len(p['rear_to_safe'][2])}、{len(p['rear_to_safe'][3])} 次达标，转前碰 {len(p['rear_to_front'][2])}、{len(p['rear_to_front'][3])} 次。C 原已达标的 {p['initial_safe_n']} 例，换成 A、U 分别失去 {len(p['safe_loss'][2])}、{len(p['safe_loss'][3])} 例。物理缺测 0，新预测缺测 {len(cross['missing'])}，两版对照不可配对的起点 {len(cmp['meta']['missing'])}。",'',
        '## 3　互换与同向保持','',
        '互换的每端恰好有一个达标臂，且两端不同。只有两端均只允许该臂才算严格命中。双变速两组与单变速共享起点，不能相加当作独立重复。同一唯一臂保持也按两端集合完全正确计数。','',
        '| 条件 | 总对数 | 互换布局数 | 旧动态双中 | 纯几何双中 | 分项点预测双中 | 分项下界双中 | 下界同一唯一臂保持 |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for k,title in names.items():
        t0.append(f"| {title} | {len(diag['pairs'][k])} | {len(pairing[k]['swap']['layouts'])} | {hit(k,'adaptive')} | {hit(k,'geometry')} | {hit(k,'point')} | {hit(k)} | {hit(k,'allow','stable')} |")
    t0+=['','| 互换条件 | 起点对 | 实测唯一臂 | 下界许可 | 首端 U / A 净空 | 末端 U / A 净空 |','|---|---|---|---|---:|---:|']
    for k,title in names.items():
        for i,j in pairing[k]['swap']['pairs']:
            x,y=diag['data'][i],diag['data'][j]
            t0.append(f"| {title} | L{i:02d} → L{j:02d} | {code(x['real'])} → {code(y['real'])} | {code(x['allow'])} → {code(y['allow'])} | {pair(x['gaps'])} | {pair(y['gaps'])} |")
    if not any(v['swap']['pairs'] for v in pairing.values()):t0.append('| 无互换支持 | — | — | — | — | — |')
    t0+=['','## 4　净空排序和配对变化','',
        'Δ 是 A 减 U 的全程最小净空。绝对值不超过 10⁻⁹ m 计平局。Δ 变号不要求有动作跨过 50 mm。配对变化误差按两端 Δ 之差计算，单位 mm，使用未扣留量的点预测。','',
        '| 改变对象 | 预测 | 反转双中 | 同向双中 | 变化 RMSE |','|---|---|---:|---:|---:|']
    for axis in ['rear','front']:
        for tag,k in [('原更新读出','base'),('分项读出','update')]:
            t0.append(f"| {names[axis]} | {tag} | {direction(cmp['pairs'][axis],k)} |")
    t0+=['',f"后人配对 RMSE 的旧减新差值，分层整布局重抽 10,000 次的 95% 描述区间为 {interval} mm。仅 8 个布局，两侧与同布局在重抽中捆绑。",'']
    for tag,k in [('原更新读出','base'),('分项读出','update')]:
        z=cmp['models'][k]
        t0.append(f"- {tag}非平判对 {len(z['right'])}，方向相反 {len(z['opposite'])}，非平判平 {len(z['missed'])}，真平判对 {frac(len(z['ties']),len(cmp['meta']['true_ties']))}。")
    for who,z in zip(['前人','后人'],diag['speeds']):
        t0.append(f"- 由物理坐标核验{who}变速，估计变化方向正确 {frac(z['correct'],z['n'])}，换速后速率绝对误差均值 {mm(z['mae'])} mm/s。")
    t0+=['','## 5　逐项核对不一致的许可','',
        '误放按实测最小项展开，漏保按预测下界最小项展开。后五列均为所展开分项的毫米值。接触者的实测净空按零计，线性预测可小于零。','',
        '| 起点与臂 | 错误 | 实测限制项 | 下界限制项 | 展开项 | 实测 | 纯几何 | 点预测 | 留量 | 下界 |','|---|---|---|---|---|---:|---:|---:|---:|---:|']
    for e in diag['errors']:
        t0.append(f"| L{e['i']:02d} {e['arm']} | {e['kind']} | {e['measured']} | {e['limiter']} | {e['explained']} | "+' | '.join(mm(1000*e[k]) for k in ['y','proxy','mean','margin','lo'])+' |')
    if not diag['errors']:t0.append('| 无 | — | — | — | — | — | — | — | — | — |')
    t0+=['',f"误放中有 {sum(e['contact'] is not None for e in errors)} 次实际接触。所有起点的实测和预测许可、交会分组及估速读回见[逐项 JSON](../../../runs/t817_direction_control/t1059_paper/CASES.json)。",'',
        '## 6　结论边界与收据','']
    for k,title in [('complete','数据完整'),('zero','两臂零误放'),('retention','每臂保留至少九成'),('unique_support','仅后人变速互换覆盖至少两布局'),('unique_correct','仅后人变速互换有样本且全对'),('rank_support','后人排序反转有样本'),('rank_reverse','反转双中不减少'),('rank_same','同向双中不减少'),('rank_rmse','配对 RMSE 不升')]:
        t0.append(f"- {title}　{'通过' if g[k] else '未通过'}")
    t0+=['','这是受控模拟横穿任务。拟合假定横向匀速分段、换速时刻已知、行人为圆，未来使用名义车速。270° 激光存在盲区。按几何边界富集后，横距与速度仍可能相关，不能声称消除捷径。后人单独变速的互换主检验不能由双人变速代替。经验下界不具备分布外覆盖保证。','',
        '[旧批复核](../../../runs/t817_direction_control/t1057_split/CHECK.json) · [冻结读出](../../../runs/t817_direction_control/t1057_split/vector.json) · [物理收据](../../../runs/t817_direction_control/t1058_factor/LOCAL_READBACK.json) · [预测原件](../../../runs/t817_direction_control/t1059_response/FORECAST.json) · [独审](../../../runs/t817_direction_control/t1059_response/check/RESULT.json) · [独审收据](../../../runs/t817_direction_control/t1059_response/LOCAL_READBACK.json) · [图文收据](../../../runs/t817_direction_control/t1059_paper/LOCAL_READBACK.json)']
    en=f"""# Separating clearance ranking from changes in the sole qualifying intervention

We evaluated two fixed drive interventions sharing the same observation and control prefix through 3.6 s. U returned to nominal drive and A reduced drive until 6 s. Qualification required arrival and at least 50 mm clearance from all three pedestrians throughout the episode. The readout was evaluated offline and never selected a command.

We aligned 19 partial scans spanning 270 degrees and estimated two piecewise lateral motions from surface returns. The change times were known by design. We fitted separate ridge corrections to nominal geometric clearance for the common history and each of the two future interventions, separately for the front and rear crossings. Only arrival trajectories were used to estimate future residuals. All outcomes counted at evaluation. For each component we scaled the empirical one-sided 95th percentile of out-of-layout overestimation by a leverage factor. These empirical margins provide no formal guarantee under distribution shift.

The three development batches were each held out in turn. The method retained 63 of 66 qualifying U interventions and 115 of 121 qualifying A interventions without a false permission. The three motivating cases were classified correctly, although historical clearance was underestimated in the earlier L63 case. These batches informed the design.

The independent stress test included eight layouts with two reflections and four speed combinations each. With the previous adaptive margin, {keep(prior,0)} qualifying U and {keep(prior,1)} qualifying A interventions were retained, with {prior['false'][0]} and {prior['false'][1]} false permissions. With the separated bounds the corresponding counts were {keep(target,0)} and {keep(target,1)}, with {target['false'][0]} and {target['false'][1]} false permissions. The change in the A-minus-U contrast under the rear-speed intervention had RMSE {mm(rank['base']['rmse'])} mm for the previous point predictor and {mm(rank['update']['rmse'])} mm for the separated predictor. The stratified layout bootstrap interval for the difference was {interval} mm.

Of 32 pairs varying rear speed alone, {n} switched the sole qualifying intervention across {fam} layouts. Both permission sets were exactly correct for {len(s['correct']['allow'])} such pairs. The primary support criterion required at least two layouts. Simultaneous changes to both pedestrians produced {len(pairing['joint']['swap']['pairs'])} switches along the slow–slow to fast–fast diagonal and {len(pairing['opposed']['swap']['pairs'])} on the other diagonal. Neither diagonal replaces the rear-only test. A ranking reversal may occur even when both actions qualify.

The prespecified joint criterion was {'met' if C['strict'] else 'not met'}. The eight geometrically enriched layouts cannot establish prevalence, population safety or a closed-loop benefit. Both policy networks remained frozen.

[Protocol](T1058_FACTOR_PROTOCOL.md) · [Case report](T1059_SWAP_RESULTS.md) · [Figure](T1059_SWAP.png)
"""
    return '\n'.join(t0)+'\n',en

def render():
    proof,A,C=audit();old=prior()
    assert sum(v['allow']['keep'][0] for v in old['table'])==63
    assert sum(v['allow']['keep'][1] for v in old['table'])==115
    assert old['check']['retention'] and old['check']['conflicts']
    guard();assert not PAPER.exists()
    rows=read(OUT/'read/RESULT.json');pred=read(OUT/'FORECAST.json')
    diag=diagnose(rows,pred,read(OUT/'test_read/RESULT.json'),A['cross'],read(REG)['cards'])
    cnt=article(old,A,C,diag)
    paths=[D/'T1059_SWAP_RESULTS.md',D/'T1059_PAPER_NOTE.md'];pic=D/'T1059_SWAP.png';seal=PAPER/'LOCAL_READBACK.json'
    for p in [*paths,pic]:assert not p.exists()
    linked={(D/k).resolve() for content in cnt for k in re.findall(r'\]\(([^)]+)\)',content)}
    assert all(k.is_file() or k in [*paths,pic,seal,PAPER/'CASES.json'] for k in linked),linked
    assert all(k.is_relative_to(ROOT) for k in linked)
    guard();PAPER.mkdir()
    with tempfile.TemporaryDirectory(dir=PAPER,prefix='mpl_') as dr:
        os.environ['MPLCONFIGDIR']=dr;image=plot(A,diag)
    assert image[:8]==b'\x89PNG\r\n\x1a\n'
    with pic.open('xb') as f:f.write(image)
    assert pic.read_bytes()==image
    write(PAPER/'CASES.json',dict(old=old,held_out=diag))
    for file,content in zip(paths,cnt):
        with file.open('x') as f:f.write(content)
        assert file.read_text()==content
    write(PAPER/'EXIT_AND_HASH.json',dict(proofs=proof,pid=os.getpid(),ticks=workers.fixed.base.service.startticks(os.getpid()),
         remote=False,fit_seal=_sha(q.STORED/'LOCAL_READBACK.json'),gates=C['gates'],actor_updates=0,sha={str(p.name):_sha(p) for p in paths+[pic]}))
    fs=[Path(__file__).resolve(),PAPER/'EXIT_AND_HASH.json',PAPER/'CASES.json',*paths,pic,q.STORED/'LOCAL_READBACK.json',H/'LOCAL_READBACK.json',OUT/'LOCAL_READBACK.json']
    assert sum(p.stat().st_size for p in fs)+proof[1]['bytes']<95*2**20
    t.receipt(fs,seal);assert all(k.is_file() for k in linked)
    print('SHA',_sha(seal))
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        render()
