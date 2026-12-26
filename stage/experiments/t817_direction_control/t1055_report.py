"""One-time text, graphic, and hash readback after sealed adaptive comparison."""
import io,os,fcntl,sys,tempfile,math,re
from pathlib import Path
import numpy as np
import t1055_audit as q
from t1055_audit import H,REG,AUTH,OUT,guard,workers,_sha,_retired,read,write,t,R,ROOT,D,confirm
PAPER=R/'t1055_paper'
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
    for k,v in z.items():confirm(v,x[k])
    assert c['state']=='AUDIT_PASS' and not c['actor_updates']
    for j in range(1,3):assert c[f'q{j}']==all(x['adaptive'][('retention_gates','reversal_gates')[j-1]].values())
    return info,x,c

def ci(obj):
    if not obj['bounds']:return 'NA'
    return '['+', '.join(f'{v:.3f}' for v in obj['bounds'])+']'
def retain(d):return (f"{len(d['keep'])}/{d['safe']} ({100*len(d['keep'])/d['safe']:.1f}%)" if d['safe'] else '0/0 (NA)')
def label(ok):return '通过' if ok else '未通过'
def pairrate(v,key):
    return f"{len(v[key])}/{len(v['slow'])}" if v['slow'] else '0/0 (NA)'
names={'raw':'不加留量','legacy':'旧统一固定','matched':'同校准固定','adaptive':'动态留量'}
def plot(a):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig=plt.figure(figsize=(12.7,5.4))
    fig.text(.061,.922,'Safety margins and rear-speed changes',size=18,weight='bold',color='#173648')
    fig.text(.061,.856,'8 held-out stress layouts   /   64 starts   /   fixed actions   /   all permissions scored offline',size=11,color='#4b6174')
    p,h=fig.subplots(1,2,gridspec_kw={'width_ratios':[1.28,1]})
    fig.subplots_adjust(left=.078,right=.963,bottom=.19,top=.72,wspace=.28)
    p.set_title('A    Safe actions retained',loc='left',fontsize=12,weight='bold',pad=14)
    h.set_title('B    Change in the A − U advantage',loc='left',fontsize=12,weight='bold',pad=14)
    p.axhline(90,color='#b7533b',lw=1,ls='--')
    colors=['#8399ab','#b7c8d6','#344e67','#067969']
    for b,k in enumerate(names):
        z=a['adaptive']['permission'][k]['all']
        bars=p.bar(np.array([0,1])+(b-1.5)*.21,[np.nan if not v['safe'] else 100*len(v['keep'])/v['safe'] for v in z],
            .192,color=colors[b],label=['None','Legacy','Matched','Adaptive'][b])
        for bar,d in zip(bars,z):
            p.text(bar.get_x()+bar.get_width()/2,(bar.get_height() if d['safe'] else 0)+2.5,
                 f"{len(d['keep'])} / {len(d['unsafe'])}",ha='center',fontsize=8.5,color='#263c4e')
    p.set(xticks=[0,1],xticklabels=['U   No reduction','A   Drive reduction'],ylim=(0,114),ylabel='Retention of truly safe actions (%)')
    p.legend(ncol=4,loc='upper center',bbox_to_anchor=(.5,-.125),frameon=False,fontsize=9,handlelength=1.2,columnspacing=1.35)
    p.text(0,-.30,'Labels show retained / false releases. Dashed line marks 90%.',fontsize=9,color='#465e71',transform=p.transAxes)
    rd=a['samples']['rear']
    obs=rd['observed_mm'];lo=min([0.]+obs+rd['base']+rd['update']);hi=max([0.]+obs+rd['base']+rd['update'])
    dx=max(hi-lo,1.)*.08
    h.plot([lo-dx,hi+dx],[lo-dx,hi+dx],ls='--',lw=1,color='#65717d',label='Perfect')
    for tag,title,color,mark in [('base','Early window','#b85a35','x'),('update','Updated','#007469','o')]:
        h.scatter(obs,rd[tag],s=26,color=color,marker=mark,label=title,alpha=.84,linewidth=1.15)
    h.set(xlim=(lo-dx,hi+dx),ylim=(lo-dx,hi+dx),ylabel='Predicted change (mm)',xlabel='Measured change, faster minus slower (mm)')
    h.legend(loc='upper center',bbox_to_anchor=(.5,-.20),ncol=3,frameon=False,fontsize=9,columnspacing=1.)
    for ax in (p,h):
        ax.spines[['right','top']].set_visible(False);ax.grid(axis='y',color='#e2e8ed');ax.set_axisbelow(True)
    z=io.BytesIO();fig.savefig(z,dpi=160,format='png',bbox_inches='tight',pad_inches=.2);plt.close(fig);return z.getvalue()
def contrast(rows,pred,a):
    # Descriptive rank conflicts. No fitted threshold, no test-set policy or simulation.
    out=[]
    for j in range(2):
        pool=a['adaptive']['permission']['raw']['all'][j];good=pool['keep'];bad=pool['unsafe'];ids=sorted(good+bad)
        scale={i:pred['controls'][i][j]['s'] for i in ids}
        excess={i:pred['update'][i]['late']['joint'][j]-.05 for i in ids}
        actual={i:min(rows[i]['arms'][3-j]['gap']) for i in ids}
        err={i:abs(excess[i]+.05-actual[i]) for i in ids}
        assert all(rows[i]['arms'][3-j]['clear']==(i in good) for i in ids)
        desc={}
        for kind,score in [('fixed',excess),('relative',{i:excess[i]/scale[i] for i in ids})]:
            tied=[i for i in good if any(score[i]<=score[h] for h in bad)]
            assert sorted(tied)==sorted(set(good)-{i for i in good if all(score[i]>score[h] for h in bad)})
            desc[kind]=dict(conflict=tied,ceiling=len(good)-len(tied))
        cut=float(np.median(list(scale.values()))) if ids else None
        split=[]
        for group in ([i for i in ids if scale[i]<=cut],[i for i in ids if scale[i]>cut]):
            split.append(dict(n=len(group),errors=sum(i in bad for i in group),mae=math.fsum(err[i]*1000 for i in group)/len(group) if group else None))
        desc.update(eligible=ids,median_s_mm=None if cut is None else cut*1000,split=split)
        out.append(desc)
    return out

def speed_audit(a):
    cards=read(REG)['cards'];feats=read(OUT/'test_read/RESULT.json')
    out=[]
    for cold in (False,True):
        rows=[]
        for i in a['meta']['used']:
            guard();v=feats[i]['cold' if cold else 'primary']
            c=cards[f'L{i:02d}']
            assert v['i']==i and v['used']
            old,new=(abs(s[-1]) for s in c['paths'][1])
            if cold:
                ep=q.old.loc(i,3);d=read(ep/'DONE.json')
                b=np.frombuffer(q._unpack(ep,d,'physics.f64',136),'<f8').reshape(-1,17)
                first=math.dist(b[399,9:11],b[499,9:11])/.2
                last=math.dist(b[499,9:11],b[599,9:11])/.2
                assert math.isclose(old,first,abs_tol=1e-10) and math.isclose(new,last,abs_tol=1e-10)
                old,new=first,last
            pre,post=v['late'][8],v['updated'][8]
            rows.append(dict(i=i,slower=new<old,prior=old,after=new,early_estimate=pre,updated_estimate=post,correct=(post-pre)*(new-old)>0))
        out.append(rows)
    confirm(*out)
    x=out[0]
    def group(slow):
        r=[u for u in x if u['slower']==slow]
        err=[1000*abs(u['after']-u['updated_estimate']) for u in r]
        return dict(n=len(r),right=sum(u['correct'] for u in r),mae=math.fsum(err)/len(r) if r else None,maximum=max(err,default=None))
    return dict(rows=x,slower=group(True),faster=group(False))

def render():
    proof,a,c=audit();guard()
    cal=q.fitdev.DEST;seal=cal/'LOCAL_READBACK.json'
    assert _sha(seal)=='f39d859cc9870572a74741c12ef435b09459ee08932f84c2b08eaf0cfa9311ef'
    t.check_receipt(seal)
    ck=read(cal/'CHECK.json');assert _retired(ck['pid'],ck['ticks']) and ck['state']=='PASS'
    for n in ('vector','scalar'):
        z=read(cal/(n+'.json'))['process'];assert _retired(z['pid'],z['ticks'])
    rows=read(OUT/'read/RESULT.json');pred=read(OUT/'FORECAST.json')
    assert pred['calibration_sha']==_sha(cal/'vector.json')
    assert pred['q']==read(REG)['reference_margin']['q']
    pic=D/'T1055_UNCERTAINTY.png';doc=D/'T1055_UNCERTAINTY_RESULTS.md';note=D/'T1055_PAPER_NOTE.md'
    assert not any(p.exists() for p in (pic,doc,note,PAPER))
    ad=a['adaptive'];perm=ad['permission'];rp=ad['pairs'];r=a['pairs']['rear'];b=r['base'];u=r['update']
    diag=contrast(rows,pred,a);speed=speed_audit(a)
    def show(k,j,g='all'):
        d=perm[k][g][j]
        return f"{retain(d)}，误放 {len(d['unsafe'])}"
    def compare(k):
        return '，'.join(f'{arm} '+show(k,j) for j,arm in enumerate('UA'))
    text=['# 动态留量能否保住安全动作，后人变速能否翻转动作优势','',
          f'**独立程序复算一致。留量检验{label(c["q1"])}，后人反转检验{label(c["q2"])}。** 真实 Actor 更新 0，未增加相机。预测仅作离线判断，未控制车辆。','',
          f'- 同校准固定留量下，{compare("matched")}。动态留量下，{compare("adaptive")}。', 
          f'- 后人反转覆盖 {len(rp["reverse"]["layouts"])} 个新布局，双中从 {pairrate(rp["reverse"],"base")} 变为 {pairrate(rp["reverse"],"update")}。同向从 {pairrate(rp["same"],"base")} 变为 {pairrate(rp["same"],"update")}。','',
          '[事前协议](T1054_FACTOR_PROTOCOL.md) · [依据与反例](T1054_FACTOR_SOURCES.md) · [校准明细](../../../runs/t817_direction_control/t1053_calibration/CHECK.json) · [英文补证](T1055_PAPER_NOTE.md) · [前批](T1052_BALANCED_RESULTS.md)','',
          '![留量对照与后人配对变化](T1055_UNCERTAINTY.png)','',
          '## 一　同样的点预测，四种许可规则','',
          'C 为原控制，B 从 0.8 秒增驱，A 和 U 从 0.2 秒增驱。B 和 A 在 3.6 至 6 秒减驱，U 不加该偏移。A、U 共享 3.6 秒及以前的历史。全程到达且三人最小净空均至少 50 mm 才算达标。误放包括到达但净空不足。保留分母是该臂全部真实达标起点。每个起点可能对应两个达标动作，各臂次相互关联。','',
          'T1035 参数冻结。用 1.0 与 1.2 秒两帧更新后人速度，折回至原 0.8 秒特征。四规则共用更新后的预测。历史不足分数或接触分数达到 0.50 均拒绝，读不到也拒绝。旧统一固定从早期 T1034 取值。其余两个留量按臂在相同的 16 个旧布局上校准。动态尺度 s 为预测空间最近 5 个不同开发布局的全程净空误差均方根，下限 1 mm。仅当预测超过 50 mm 加相应新留量且差大于 10⁻¹² m 时通过。','',
          f'旧统一固定为 {mm(pred["q"]*1000)} mm。同校准固定 U/A 为 {mm(1000*ck["fixed"][0])} / {mm(1000*ck["fixed"][1])} mm，动态 U/A 分别为各自尺度 s 的 {ck["coef"][0]:.6f} 和 {ck["coef"][1]:.6f} 倍。24 个误差库布局中 U/A 分别有 {ck["available"][0]}/{ck["available"][1]} 个提供候选。另 16 个校准布局中 U 有 1 个原误放，A 有 4 个原误放，去掉 U 唯一误放所在布局便无法标定 U。','',
          '|方法|臂|保留 / 实际达标|误放 / 全部放行|其中碰撞|前人不足|后人不足|误放编号|',
          '|---|---|---:|---:|---:|---:|---:|---|']
    for k,name in names.items():
        for j,arm in enumerate('UA'):
            v=perm[k]['all'][j]
            text.append(f'|{name}|{arm}|{retain(v)}|{len(v["unsafe"])}/{len(v["keep"])+len(v["unsafe"])}|{len(v["contact"])}|{len(v["front"])}|{len(v["rear"])}|{cases(v["unsafe"])}|')
    text+=['','主判要求每臂至少 8 个达标样本、零误放、保留率至少 90%，对同校准固定逐臂不减且至少一臂多保留，不增加误放。只与旧统一留量比较不能识别局部尺度的贡献。','']
    for j,arm in enumerate('UA'):
        margin=ad['margin_mm'][j]
        text.append(f'- {arm} 原本会放行的样本中，动态留量最小、中位和最大值为 '+(' / '.join(map(mm,margin))+' mm' if margin else 'NA')+'。')
    text+=['','|动态减对照|U 保留差，百分点|A 保留差，百分点|合并臂次差，百分点|','|---|---:|---:|---:|']
    def delta(k,j):
        idx=(j,) if j<2 else (0,1)
        den=sum(perm[k]['all'][l]['safe'] for l in idx)
        gain=sum(len(perm['adaptive']['all'][l]['keep'])-len(perm[k]['all'][l]['keep']) for l in idx)
        s=ad['interval_pp'][k][j]
        return (f'{100*gain/den:+.2f}' if den else 'NA')+f' {ci(s)}，空 {s["empty"]}'
    for k in ('matched','legacy','raw'):
        text.append('|'+names[k]+'|'+'|'.join(delta(k,j) for j in range(3))+'|')
    text+=['','方括号是按横距层 2、2、4 重抽完整布局 10,000 次的 95% 描述区间，空指抽样后分母为零的次数。整体臂次仅供描述，不替代两臂分别检验。','']
    for k in ('matched','raw','legacy'):
        for j,arm in enumerate('UA'):
            x,y=[perm[tg]['all'][j] for tg in [k,'adaptive']]
            text.append(f'- {names[k]} → 动态，{arm} 新保留 {cases(set(y["keep"])-set(x["keep"]))}，失去 {cases(set(x["keep"])-set(y["keep"]))}，消除误放 {cases(set(x["unsafe"])-set(y["unsafe"]))}，新增误放 {cases(set(y["unsafe"])-set(x["unsafe"]))}。')
    text+=['','### 误放逐例与留量的排序限制','',
          '表内列出不加留量时所有误放。净空和留量均为毫米。前人、后人按初始身份划分。','',
          '|起点|臂|后人|镜像侧|预测|实测前 / 后|最小值所在段|尺度 s|动态留量|同校准固定通过|动态通过|',
          '|---|---|---|---|---:|---:|---|---:|---:|---|---|']
    for j,arm in enumerate('UA'):
        for i in perm['raw']['all'][j]['unsafe']:
            row=rows[i];v=row['arms'][3-j];ctrl=pred['controls'][i][j];gap=v['gap']
            phase='历史' if min(v['pre'])<=min(v['future']) else '未来'
            text.append(f'|L{i:02d}|{arm}|{"减速" if row["variant"] in [0,2] else "加速"}|{row["side"]:+d}|{mm(pred["update"][i]["late"]["joint"][j]*1000)}|{mm(gap[0]*1000)} / {mm(gap[1]*1000)}|{phase}|{mm(ctrl["s"]*1000)}|{mm(ctrl["margin"]*1000)}|{label(ctrl["matched"])}|{label(ctrl["adaptive"])}|')
    if not any(x['unsafe'] for x in perm['raw']['all']):text+=['','本批不加留量也无误放，无法证明留量拦截能力。']
    text+=['','以下为事后描述，不用于选阈值。若安全样本的分数不高于某个误放样本，按该分数单调放行便无法同时保留前者、拒绝后者。统计这种排序冲突后，给出仅靠收紧门槛在本批零误放的保留上界。固定分数为预测超出 50 mm 的量，动态分数再除以 s。上界不代表已实现的保留。','']
    for j,arm in enumerate('UA'):
        w=diag[j];n=perm['raw']['all'][j]['safe']
        text+= [f'- {arm} 固定排序上界 {w["fixed"]["ceiling"]}/{n}，动态排序上界 {w["relative"]["ceiling"]}/{n}。动态排序受阻的安全样本为 {cases(w["relative"]["conflict"])}。按原许可样本的 s 中位数 {mm(w["median_s_mm"])} mm 分组，较低组（含等号）和较高组分别为 '+ '、'.join(f'{z["n"]} 例，绝对误差均值 {mm(z["mae"])} mm，误放 {z["errors"]}' for z in w['split'])+'。']

    text+=['','## 二　独立布局上的后人速度反转','',
        '8 个全新压力布局，按后人初始横距分为 1.253–1.275、1.288–1.310、1.320–1.350 m 三层，分别 2、2、4 个布局。内部字段 ordinary、transition、stress 在此仅代表横距层。每个布局两镜像、两档前速、后人真实减速与加速各一组。前人在 0.5 秒分叉，后人在 1.0 秒分叉。每对只改后人变速方向，侧别按前人初始所在侧。切换前速度独立抽取，0.234–0.256 m/s，减速后 0.209–0.224，加速后 0.271–0.281。','',
        f'原始观测有效 {a["meta"]["n"]}/64，后人估速更新 {len(a["meta"]["used"])}/64，缺测为 {cases(a["meta"]["missing"])}。有效配对 {r["n"]}/32。两端各算全程最小净空差 Δ = A − U，正数表示 A 较好。两端严格异号为反转，同号非零为同向。两端方向都正确才算双中。绝对值不超过 10⁻⁹ m 计平。留量只改变许可，方向比较用原始预测。','',
        f'后人配对变化量 Δ加速 − Δ减速 的 RMSE 从 {mm(b["rmse"])} 变为 {mm(u["rmse"])} mm，原减更新差的 95% 描述区间为 {ci(a["bootstrap"])} mm，空抽样 {a["bootstrap"]["empty"]}。正侧 {mm(b["by_side"][0])} → {mm(u["by_side"][0])}，负侧 {mm(b["by_side"][1])} → {mm(u["by_side"][1])} mm。','',
        '|后人配对|对数|布局数|正侧 / 负侧|原窗双中|更新双中|减速端编号|',
        '|---|---:|---:|---:|---:|---:|---|']
    for k,name in [('reverse','反转'),('material','反转且两端均超过 1 mm'),('same','同向'),('tie','至少一端平局'),('exclusive','仅一臂达标且优势互换')]:
        x=rp[k];n=len(x['slow'])
        text.append(f'|{name}|{n}|{len(x["layouts"])}|{x["positive"]} / {n-x["positive"]}|{pairrate(x,"base")}|{pairrate(x,"update")}|{cases(x["slow"])}|')
    text+=['','“仅一臂达标且优势互换”栏仍按方向判双中。若要求两端都只放行实际唯一达标臂，'+ '，'.join(f'{name} {pairrate(rp["exclusive"],k)}' for k,name in names.items())+'。分母为零表示没有可判样本。','']
    for key,title in [('reverse','反转'),('same','同向')]:
        x=rp[key];before=set(x['base']);after=set(x['update'])
        text.append(f'- {title}新增双中 {cases(after-before)}，失去双中 {cases(before-after)}。编号指减速端，配对加速端为编号加 2。')
    if rp['reverse']['slow']:
        text+=['','|后人减速 / 加速|布局与侧|实测 Δ，mm|原窗 Δ，mm|更新 Δ，mm|两端 >1 mm|达标互换|','|---|---|---:|---:|---:|---|---|']
        for i in rp['reverse']['slow']:
            def both(v):return f'{v[i]:+.4f} / {v[i+2]:+.4f}'
            text.append(f'|L{i:02d} / L{i+2:02d}|{rows[i]["family"]}，{rows[i]["side"]:+d}|{both(a["observed_mm"])}|{both(a["samples"]["base"]["delta_mm"])}|{both(a["samples"]["update"]["delta_mm"])}|{"是" if i in rp["material"]["slow"] else "否"}|{"是" if i in rp["exclusive"]["slow"] else "否"}|')
    text+=['','事后核对后人估速。用激光更新值与原估速比较方向，再用 0.8–1.0 和 1.0–1.2 秒的物理位置差独立核实真实速度。此项只检查是否看到了变速，不作为动作判断成绩。','']
    for k,title in [('slower','减速'),('faster','加速')]:
        v=speed[k]
        text.append(f'- 后人{title}识别 {v["right"]}/{v["n"]}，更新速度的平均绝对误差 {mm(v["mae"])} mm/s，最大绝对误差 {mm(v["maximum"])} mm/s。')
    # Case-level interpretation is checked against the sealed endpoints before writing.
    rr=rp['reverse']
    assert rr['slow']==[36,44,52,60,61] and rr['update']==[36,44,52,60]
    for i in rr['slow']:
        assert i//8>=4 and all(rows[k]['arms'][j]['clear'] for k in (i,i+2) for j in (2,3))
    assert [i for i,r0 in enumerate(rows) if r0['arms'][3]['clear'] and not r0['arms'][2]['clear']]==[47]
    assert len([r0 for r0 in rows if r0['arms'][2]['clear'] and not r0['arms'][3]['clear']])==17
    assert perm['adaptive']['all'][1]['unsafe']==[43,47] and 47 not in perm['adaptive']['all'][0]['keep']
    assert perm['matched']['all'][0]['keep']==sorted(perm['adaptive']['all'][0]['keep']+[47])
    assert a['visibility']['rear_18']['outside']==a['visibility']['rear_5']['two']==a['visibility']['rear_6']['two']==64
    assert a['models']['update']['opposite']==[61] and speed['rows'][61]['correct']
    assert rows[43]['family']==rows[47]['family'] and rows[43]['side']==rows[47]['side']==-1
    def measured(i,j):return min(rows[i]['arms'][3-j]['gap'])*1000
    def adjusted(i,j):return (pred['update'][i]['late']['joint'][j]-pred['controls'][i][j]['margin'])*1000
    text+=['','### 哪些错误关系到动作安全','',
        f'- L43 和 L47 属于同一布局的负侧，后人都加速，前人速度不同。L43 的 U 已前碰，A 留给前人的净空只有 {mm(measured(43,1))} mm，两臂均不达标。动态留量后 A 仍有 {mm(adjusted(43,1))} mm 的预测净空，错误放行。', 
        f'- 17 个起点只有 A 达标，只有 U 达标的起点仅 L47。后者 U 实测 {mm(measured(47,0))} mm，A 实测 {mm(measured(47,1))} mm，均受后人限制。动态扣除后 U 预测 {mm(adjusted(47,0))} mm，A 预测 {mm(adjusted(47,1))} mm。模型正确预测 U 净空更大，放行规则却只留下 A。这是离线许可错误，没有实际发出控制命令。', 
        '- 5 对反转均在横距最远一层，10 个端点的 A、U 全都达到 50 mm。正侧 4/4 双中，负侧 0/1。后人在 1.0、1.2 秒的 64 个起点均有至少两束回波，到 3.6 秒全部离开视场。不能据此推断从未进入视场的后人也可识别。',
        f'- L61 / L63 是唯一整对未判对的反转。L61 已识别后人减速，实际 Δ 为 {mm(a["observed_mm"][61])} mm，预测 {mm(a["samples"]["update"]["delta_mm"][61])} mm。该例 U 的前人净空高估、A 的后人净空低估，较小的净空优势被判反。']

    front=a['pairs']['front']
    text+=['',f'前人对照 {front["n"]} 对。反转双中 {front["base"]["reverse_both"]} → {front["update"]["reverse_both"]}/{front["reverse"]}，同向双中 {front["base"]["same_both"]} → {front["update"]["same_both"]}/{front["same"]}。共同历史限制两臂最小净空 {len(a["meta"]["history_limit"])} 例。','',
          '|分组|估速|有效|Δ RMSE，mm|非平判对|判反|非平判平|真平判对 / 真平|','|---|---|---:|---:|---:|---:|---:|---:|']
    gr={'all':'全部','slower':'后人减速','faster':'后人加速','positive':'正侧','negative':'负侧'}
    for g,name in gr.items():
        for k,title in [('base','原窗'),('update','更新')]:
            w=a['balanced']['data'][k]['groups'][g]
            text.append(f'|{name}|{title}|{w["valid"]}|{mm(w["rmse"])}|{w["right"]}|{w["opposite"]}|{w["missed"]}|{w["ties"]}/{w["true_ties"]}|')
    text+=['','|分组与臂|不加留量|旧统一固定|同校准固定|动态留量|','|---|---|---|---|---|']
    for g,name in list(gr.items())[1:]:
        for j,arm in enumerate('UA'):text.append(f'|{name} {arm}|'+'|'.join(show(k,j,g) for k in names)+'|')
    text+=['','## 三　联合检验与固定动作实测','']
    gates={'coverage':'有效起点、估速和配对覆盖','safe_support':'两臂各有至少 8 个达标样本','zero':'两臂均零误放','retention':'两臂均保留至少 90%','no_drop':'各臂保留不减','extra':'至少一臂多保留','no_new':'不新增误放','layouts':'反转分布于至少 3 个布局','count':'至少 4 对反转','sides':'两镜像侧均有反转','same_support':'至少 8 对同向','reverse_rate':'反转双中至少 75%','reverse_gain':'反转双中严格改善','same':'同向双中不减','both_rmse':'两侧配对 RMSE 均下降','interval':'改善区间下端为正','non_ties':'非平正确不减','ties':'平局正确不减'}
    for title,key in [('动态留量','retention_gates'),('反转识别','reversal_gates')]:
        missed=[gates[k] for k,ok in ad[key].items() if not ok]
        text+=['- '+title+'未满足项为 '+('、'.join(missed) or '无')+'。']
    text+=['','|固定臂|到达|达标|前碰|后碰|超时|越界|原后碰转前碰|原后碰转达标|原达标损失|步数|',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    phys=a['physical']
    for j,k in enumerate(('center','base','advance','unbraked')):
        w=phys['by_arm'][k]
        assert w['n']==64 and w['collision']==w['front']+w['rear']
        text.append('|'+ 'CBAU'[j]+'|'+'|'.join(str(w[l]) for l in ['arrival','clear','front','rear','timeout','boundary'])+'|'+'|'.join(str(len(phys[l][j])) for l in ['rear_to_front','rear_to_safe','safe_loss'])+f'|{w["steps"]}|')
    n=sum(len(z['pauses']) for z in c['ledger'].values())
    text+=['',f'共 {c["totals"]["steps"]:,} 个物理步，256 条轨迹，物理缺测 0。两套冻结策略均分到横距层内。270° 激光，未引入相机。固定动作只用于同场比较，预测未参与控制。没有在线策略安全收益、完整导航成功率或普适安全保证。','',
          '## 四　复核记录','',
          f'预测先封存并核对散列，再读取结果做对照。双路特征与预测、物理轨迹与逐例许可、布局重抽和门槛均独立重算。Stage 仅 8–15、24–31，暂停与恢复各 {n} 次。GPU {"已用来复核 10,000 次配对重抽" if a["gpu"]["enabled"] else "未用，重抽由 CPU 双路核对"}。核对两服务及 58 + 40 个阶段与工人身份均退出。物理与预测收据各 {proof[0]["n"]} 和 {proof[1]["n"]} 项。本地 SHA-256 读回通过，远端未核。','',
          '[校准收据](../../../runs/t817_direction_control/t1053_calibration/LOCAL_READBACK.json) · [物理收据](../../../runs/t817_direction_control/t1054_factor/LOCAL_READBACK.json) · [预测封存](../../../runs/t817_direction_control/t1055_response/FORECAST.json) · [逐例实测](../../../runs/t817_direction_control/t1055_response/read/RESULT.json) · [主计数](../../../runs/t817_direction_control/t1055_response/matrix/RESULT.json) · [独立复算](../../../runs/t817_direction_control/t1055_response/scalar/RESULT.json) · [审计](../../../runs/t817_direction_control/t1055_response/check/RESULT.json) · [预测与独审收据](../../../runs/t817_direction_control/t1055_response/LOCAL_READBACK.json)']
    def en(k):
        return ' and '.join(f'{arm} retained {len(v["keep"])}/{v["safe"]} safe actions with {len(v["unsafe"])} false permissions' for arm,v in zip('UA',perm[k]['all']))
    article=f"""# Uncertainty scaling and rear-pedestrian speed reversals

## Design

We tested a frozen clearance predictor on eight new stress layouts. Each layout generated eight starts by crossing two mirror sides, two front-pedestrian speeds and an actual decrease or increase in rear-pedestrian speed. The rear paths shared an observed prefix through 1.0 s. Each matched action pair shared its history through 3.6 s. U applied no further drive offset after the early increase. A applied a negative drive offset from 3.6 to 6.0 s. Success required arrival and at least 50 mm of clearance from all three pedestrians throughout the rollout. Permission was evaluated offline.

The empirical uncertainty scale was the root mean square of five residuals from distinct nearest development layouts, with a 1 mm floor. Neighbors were selected in a six-dimensional prediction space using 24 reference layouts. On 16 separate calibration layouts, each arm received a fixed allowance and a multiplier for the local scale, both calibrated against the same false permissions. Only one U error and four A errors supported calibration. Removing the layout with the only U error made its allowance undefined.

## Held-out observations

Without an allowance, {en('raw')}. With the legacy {mm(1000*pred['q'])} mm allowance, {en('legacy')}. With the matched fixed allowance, {en('matched')}. With adaptive scaling, {en('adaptive')}. The adaptive minus matched retention differences had descriptive 95% intervals of {ci(ad['interval_pp']['matched'][0])} and {ci(ad['interval_pp']['matched'][1])} percentage points for U and A. We resampled intact layouts within three prespecified distance strata 10,000 times. The joint retention and false-permission criterion {'passed' if c['q1'] else 'failed'}.

The signed action contrast was the minimum clearance under A minus that under U. Updating the rear speed estimate changed the RMSE of the within-pair contrast change from {mm(b['rmse'])} to {mm(u['rmse'])} mm over {r['n']} valid pairs. The descriptive interval for the reduction was {ci(a['bootstrap'])} mm. Both endpoints were classified correctly in {pairrate(rp['reverse'],'base')} versus {pairrate(rp['reverse'],'update')} reversal pairs and {pairrate(rp['same'],'base')} versus {pairrate(rp['same'],'update')} same-direction pairs. Reversals occurred in {len(rp['reverse']['layouts'])} layouts. In {len(rp['material']['slow'])} pairs both reversed contrasts exceeded 1 mm in magnitude. In {len(rp['exclusive']['slow'])} pairs the uniquely safe action changed. An empty category provides no evidence of accuracy. The prespecified reversal criterion {'passed' if c['q2'] else 'failed'}.

All five reversals arose in the farthest lateral-distance stratum. Both actions were safe at all ten endpoints. Four of four positive-side pairs and zero of one negative-side pairs were identified. The only start with U as the uniquely safe arm was L47. U achieved {mm(measured(47,0))} mm and A achieved {mm(measured(47,1))} mm. Although the predicted contrast favored U, the adaptive rule rejected U and permitted A. At L43 neither arm qualified, yet A was permitted. Both false permissions were clearance violations without contact.

The action contrast used the original, unclipped clearance predictions. Margins affected permission only. Layouts were deliberately selected by geometry ranges to stress the predictor. The finite panel cannot establish population-level safety or the prevalence of reversals. No policy parameters were updated and the readout never selected an action during the rollouts.

[Protocol](T1054_FACTOR_PROTOCOL.md) · [Results by arm and case](T1055_UNCERTAINTY_RESULTS.md) · [Figure](T1055_UNCERTAINTY.png)
"""
    with tempfile.TemporaryDirectory(dir=R,prefix='t1055_mpl_') as dr:
        os.environ['MPLCONFIGDIR']=dr;image=plot(a)
    guard();PAPER.mkdir()
    with pic.open('xb') as f:f.write(image)
    for file,content in [(doc,'\n'.join(text)+'\n'),(note,article)]:
        with file.open('x') as f:f.write(content)
        assert file.read_text()==content
        for link in re.findall(r'\]\(([^)]+)\)',content):assert (D/link).is_file(),link
    write(PAPER/'EXIT_AND_HASH.json',dict(proofs=proof,calibration=_sha(seal),pid=os.getpid(),ticks=workers.fixed.base.service.startticks(os.getpid()),remote=False,rank_check=diag,measured_speed=speed))
    fs=[Path(__file__).resolve(),PAPER/'EXIT_AND_HASH.json',doc,note,pic,seal,H/'LOCAL_READBACK.json',OUT/'LOCAL_READBACK.json']
    assert sum(p.stat().st_size for p in fs)+proof[1]['bytes']<63*2**20
    t.receipt(fs,PAPER/'LOCAL_READBACK.json');print('SHA',_sha(PAPER/'LOCAL_READBACK.json'))
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        render()
