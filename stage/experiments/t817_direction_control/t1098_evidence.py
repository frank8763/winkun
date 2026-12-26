"""Cross-check actual wide-action reversals and plot independent gate evidence."""
import json,itertools,gzip,collections,os
from pathlib import Path
import numpy as np
import t1091_r1_exporter as x
O=x.RUNS/'t1098_readout'
S=x.RUNS/'t1097_returns'
def main(g):
    assert x.read(O/'INDEPENDENT.json')['status']=='PASS_RECOMPUTATION'
    dx=x.read(O/'DIAGNOSIS.json')
    score=x.read(O/'score/RESULT.json')
    dev=x.read(S/'split_manifest.json')['DEVELOPMENT']
    pred=x.read(O/'score/PREDICTIONS.json')
    q0=dict(zip(pred['qkeys'],pred['q']))
    q={r['episode_id']:q0[r['row_hash']] for r in map(json.loads,(O/'preflight/manifest.jsonl').open()) if r['row_hash'] in q0}
    counter=collections.Counter()
    reversals=[]
    epp={p.parent.name:p.parent for p in (S/'physical').glob('slot*/T1097*-B*/DONE.json')}
    y={k:x.read(epp[k]/'DONE.json')['rows'][0]['rtg'] for k in q}
    for f in dev:
        for a,b in itertools.combinations([1,2,3,4],2):
            keys=[[f+'-V%d-B%d'%(v,arm) for arm in [a,b]] for v in [0,1]]
            act=lambda k:json.loads((epp[k]/'decisions.jsonl').read_text().splitlines()[5])['command']['a']
            assert all(act(l)==act(r) for l,r in zip(*keys))
            truth=[y[k]-y[h] for k,h in keys]
            forecast=[q[k]-q[h] for k,h in keys]
            assert abs(forecast[0]-forecast[1])<1e-10
            cls='reversed' if truth[0]*truth[1]<0 else 'same'
            counter[cls]+=1
            counter[cls+'_both_right']+=int(all(i*j>0 for i,j in zip(truth,forecast)))
            if cls=='reversed':reversals.append(dict(family=f,branches=[a,b],return_diff=truth,predicted_diff=forecast))
    assert counter==dx['split']['DEVELOPMENT']['rear_speed_change_fixed_wide_pairs']
    assert len(reversals)==6
    cols=dx['mixed_development']
    for key,v in cols.items():
        g.check()
        with gzip.open(epp[key]/'ticks.jsonl.gz','rt') as fp:tt=list(map(json.loads,fp))
        assert min(t['gap'][1] for t in tt[500:800])*1000==v['rear_min_t501_800_mm']
        assert tt[-1]['gap'][1]*1000==v['final_rear_mm']
        assert next(t['step'] for t in tt if t['gap'][1]<.05)==v['first_below_rear_step']
        assert tt[-1]['status']==v['terminal'] and len(tt)==v['step']
    x.write(O/'PAIR_RECROSS.json',dict(post_hoc=True,reversals=reversals,counters=counter,verified_branches=len(cols),
            source=x.sha(Path(__file__)),diagnosis=x.sha(O/'DIAGNOSIS.json'),resources=g.stats(),**x.BASE))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    bold=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc')
    fig=plt.figure(figsize=(13.2,6.6),facecolor='#fafbfc')
    ink='#142e43';blue='#126963';red='#b84b31';muted='#465e71'
    def text(x,y,t,size=12,color=ink,heavy=False):
        fig.text(x,y,t,fontsize=size,color=color,fontproperties=bold if heavy else font,va='center')
    text(.048,.933,'后方碰撞预警与动作排序',22,heavy=True)
    text(.048,.863,'独立开发集  ·  12 个布局族，27 个起点，243 条短轨迹  ·  Actor 冻结',12,muted)
    text(.05,.765,'A     同起点动作排序准确率',14,heavy=True)
    text(.535,.765,'B     终局分化的唯一起点  F0046-V1',14,heavy=True)
    ax=fig.add_axes([.175,.238,.3,.44])
    ax.set_facecolor('#fafbfc')
    pairs=score['q']['pairs']
    order=['all','wide+B0','local+B0','different_terminal']
    acc=[100*pairs[k]['accuracy'] for k in order]
    ax.barh(range(4),acc,color=[blue,blue,blue,red],height=.52)
    ax.set_yticks(range(4),['全部','宽域和原控制','局部和原控制','碰撞与超时分化'],fontproperties=font,fontsize=11)
    ax.invert_yaxis()
    ax.set_xlim(0,101)
    for n,k in enumerate(order):
        v=pairs[k]
        ax.text(acc[n]-2,n,f"{v['correct']}/{v['n']}   {acc[n]:.1f}%",ha='right',va='center',fontsize=10,color='white',fontweight='bold')
    ax.axvline(95,color='#727e88',ls='--',lw=1.3)
    ax.set_xticks([0,25,50,75,95],['0','25','50','75','95%'])
    ax2=fig.add_axes([.565,.238,.388,.44])
    ax2.set_facecolor('#fafbfc')
    ax2.axhline(0,color='#95a5ae',lw=.9)
    ax2.set_xlim(-.6,8.6)
    ax2.set_ylim(-8,8)
    ax2.set_xticks(range(9),['B'+str(k) for k in range(9)])
    ax2.set_yticks([-6,-3,0,3,6])
    for j,k in enumerate(sorted(cols)):
        r=cols[k]
        col=red if r['terminal']=='collision' else blue
        ax2.plot([j,j],[r['predicted'],r['G']],lw=1.6,color=col,alpha=.55)
        ax2.scatter([j],[r['predicted']],s=54,facecolors='white',edgecolors=ink,lw=1.5,zorder=3)
        ax2.scatter([j],[r['G']],s=50,color=col,zorder=4)
    for t in (ax,ax2):
        for s in t.spines.values():s.set_visible(False)
        t.tick_params(length=0,pad=7,colors=muted,labelsize=10)
    text(.057,.156,'虚线为 95% 门槛。分组共用 B0，分母不可相加。',10,muted)
    text(.54,.156,'○  Q 预测',11,ink)
    text(.648,.156,'●  后碰回报',11,red)
    text(.778,.156,'●  超时回报',11,blue)
    text(.05,.065,'九条轨迹在第 801–803 步都跌破 50 mm。四条超时轨迹的末步后方净空仅 0.033–0.302 mm，均未达到安全要求。',11,ink,True)
    path=x.DOC/'T1098_GATE.png'
    assert not path.exists()
    fig.savefig(path,dpi=150)
    plt.close(fig)
    print(counter, len(cols))
if __name__=='__main__':
    with x.locked():main(x.Guard())
