"""Paired contrast between two frozen-prefix conditions. Evidence summaries and figure only."""
from pathlib import Path
import collections, os, time, traceback, json,math,statistics
import t1091_r1_exporter as x
A=x.RUNS/'t1109_fork';B=x.RUNS/'t1110_natural';C=x.RUNS/'t1107_transfer';O=B/'analysis'
def compare(g):
    for src in [A,B,C]:
        assert x.read(src/'analysis/INDEPENDENT.json')['status']=='PASS_RECOMPUTATION'
    assert x.read(A/'REGISTRATION.json')['cards']==x.read(B/'REGISTRATION.json')['cards']
    assert x.read(A/'zero/RESULT.json')['cards']==x.read(B/'zero/RESULT.json')['cards']
    names=sorted(x.read(A/'REGISTRATION.json')['cards'])
    p,q=[x.read(src/'analysis/CASES.json') for src in [A,B]]
    motions={};different=0;cross=set()
    for i,n in enumerate(names):
        g.check()
        for b in range(5):
            lab=n+'-B'+str(b)
            pair=[list(map(json.loads,(s/'physical'/f'slot{i%16}'/lab/'decisions.jsonl').open())) for s in (A,B)]
            assert pair[0][0]==pair[1][0] and pair[0][1]['frame']==pair[1][1]['frame']
            assert pair[0][1]['command']!=pair[1][1]['command']
            if min(map(len,pair))<=6:continue
            if b:assert pair[0][6]['command']==pair[1][6]['command']
            for ds in pair:cross.add((ds[6]['observation_hash'],ds[6]['action_hash']))
            different+=int(pair[0][6]['observation_hash']!=pair[1][6]['observation_hash'])
    assert different==160 and len(cross)==320
    for b in range(5):
        rs=[(p[n+'-B'+str(b)],q[n+'-B'+str(b)]) for n in names]
        motions[b]=dict(changes=dict(collections.Counter(u['outcome']+'->'+v['outcome'] for u,v in rs)),
           gain=sum(v['safe'] and not u['safe'] for u,v in rs),loss=sum(u['safe'] and not v['safe'] for u,v in rs),
           both_safe=sum(u['safe'] and v['safe'] for u,v in rs))
    comparisons={}
    for src in [A,B]:
        cases=x.read(src/'analysis/CASES.json')
        info={}
        for b in range(5):
            r=[cases[n+'-B'+str(b)] for n in names]
            g.check()
            info[b]={}
            for sub in ['W0','W1','V0','V1']:
                z=[v for n,v in zip(names,r) if sub in n]
                info[b][sub]=dict(front=sum(v['outcome']=='front' for v in z),rear=sum(v['outcome']=='rear' for v in z),
                   safe=sum(v['safe'] for v in z),n=len(z))
        comparisons[src.name]=info
    x.write(O/'PREFIX.json',dict(direction='T1109 -> T1110',changes=motions,summary=comparisons,
       distinct=len(cross),changed_histories=different,source=x.sha(Path(__file__).resolve()),resources=g.stats(),**x.identity(),**x.BASE))
    print(motions)
def figure(g):
    os.environ['MPLCONFIGDIR']=str(O/'mpl')
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    import numpy as np
    mpl.rcParams.update({'font.family':'Noto Sans CJK SC','font.size':11,'axes.unicode_minus':False,'axes.spines.top':False,
      'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'text.color':'#152D40','xtick.color':'#405566','ytick.color':'#405566'})
    f,axes=plt.subplots(2,2,figsize=(15,9.5))
    f.subplots_adjust(left=.13,right=.965,top=.81,bottom=.115,wspace=.31,hspace=.56)
    f.text(.04,.944,'单拍动作能否同时避碰并留足 50 毫米？',fontsize=22,weight='bold')
    f.text(.04,.902,'每臂 32 个起点，逐步核对两人净空。T1109 和 T1110 使用相同布局，只有分叉前的控制不同。',fontsize=12)
    colors=['#853B56','#CA6329','#A9BECF','#097B71']
    f.legend(handles=[Patch(color=c,label=n) for c,n in zip(colors,['后碰','前碰','无碰但不足 50 mm','全程双人均达 50 mm'])],
       loc='upper right',bbox_to_anchor=(.967,.965),ncol=2,frameon=False)
    for ii,(ax,src,title) in enumerate(zip(axes.flat,[C,A,B],['a   多拍恢复  ·  新开发布局','b   单拍分叉  ·  先避让五拍','c   单拍分叉  ·  自然行驶至分叉'])):
        g.check()
        names=['B0  原控制','B1  恢复原控制','B2  零轮速目标','B3  低驱回正','B4  延迟减驱'] if ii==0 else ['B0  冻结查询','B1  低驱近回正','B2  低驱负转','B3  高驱近回正','B4  高驱负转']
        arms=x.read(src/'analysis/RESULT.json')['arms']
        for j,row in enumerate(arms.values()):
            if not ii:row=row['all']
            bar=[row['rear'],row['front'],32-row['rear']-row['front']-row['safe'],row['safe']]
            left=0
            for h,num in enumerate(bar):
                if num:ax.barh(j,num,left=left,color=colors[h],height=.68)
                if num:ax.text(left+num/2,j,str(num),ha='center',va='center',color='#142E42' if h==2 else 'white',weight='bold',fontsize=10)
                left+=num
        ax.set_yticks(range(5),names);ax.invert_yaxis();ax.set_xlim(0,32);ax.set_xticks(range(0,33,8))
        ax.set_title(title,loc='left',pad=13,fontsize=14,weight='bold');ax.tick_params(length=0,pad=7)
    ax=axes.flat[-1]
    ax.set_title('d   同起点差异对中，回报偏向更安全一侧的比例',loc='left',fontsize=13,weight='bold',pad=13)
    labels=[];i=0
    for src in [C,A,B]:
        z=x.read(src/'analysis/RESULT.json')
        for lab in ('alive','safe'):
            if src==C:
                u=z['counts']['all']['survive' if lab=='alive' else lab]
                n=u['actual']['n'];x1=u['actual']['better'];x2=u['once']['better']
            else:
                u=z['groups']['all'][lab];n=u['n'];x1=u['raw'][0];x2=u['once'][0]
            labels.append(src.name[:5].upper()+('  无碰' if lab=='alive' else '  50 mm'))
            if n:
                ax.plot([100*x1/n,100*x2/n],[i,i],color='#9CB1C1',lw=2.5,zorder=1)
                ax.scatter(100*x1/n,i,s=65,color='#364C8A',zorder=2)
                ax.scatter(100*x2/n,i,s=58,color='#008271',marker='D',zorder=3)
                ax.text(107,i,f'{x1} → {x2} / {n}',va='center',fontsize=10)
            else:ax.text(5,i,'无差异对',va='center')
            i+=1
    ax.set_yticks(range(6),labels);ax.set_ylim(5.6,-.6);ax.set_xlim(-3,145);ax.set_xticks([0,25,50,75,100],['0','25','50','75','100%'])
    ax.tick_params(length=0,pad=5);ax.grid(axis='x',alpha=.2)
    ax.scatter([],[],color='#364C8A',label='原生回报');ax.scatter([],[],color='#008271',marker='D',label='接近项只计最差一次')
    ax.legend(loc='upper center',bbox_to_anchor=(.47,-.12),ncol=2,frameon=False,fontsize=10)
    f.text(.04,.027,'固定反事实，未更新 Actor。无碰均为观察至 3.6 秒超时，未证明到达。差异对共享起点，不能当作独立布局。图 d 的改算仅用于诊断。',fontsize=10,color='#455A6B')
    path=x.DOC/'T1110_COUNTERFACTUAL.png'
    assert not path.exists()
    f.savefig(path,dpi=155,facecolor='white')
    plt.close(f)
if __name__=='__main__':
    with x.locked():
        try:
            g=x.Guard();compare(g);figure(g)
        except Exception:
            x.write(O/f'COMPARE_FAIL_{time.time_ns()}.json',dict(trace=traceback.format_exc()));raise
