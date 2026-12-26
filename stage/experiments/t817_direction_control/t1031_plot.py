"""Two figures, from the locked tables only."""
import fcntl,io,os,tempfile
import numpy as np
from t1031_audit import R,D,OUT,s,guard
FIG=D/'T1031_OUTCOMES.png';FIG2=D/'T1031_MIRROR_AND_RISK.png'
NAMES=['原控制','0.8 秒增驱后减驱','0.2 秒增驱后减驱','0.2 秒增驱不减驱','原两阶段加负转','原两阶段加正转']
MODES=['split','direct','blind','constant'];TITLES=['分人取小','直接回归','去速度分人','常量']
def draw(z,save=True):
    assert save
    with tempfile.TemporaryDirectory(dir=OUT) as cache:
        os.environ['MPLCONFIGDIR']=cache;os.environ['XDG_CACHE_HOME']=cache
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.font_manager import FontProperties
        from matplotlib.patches import Rectangle
        reg=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
        bold=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc')
        ink='#142F43';gray='#456574';green='#08796E';orange='#BE491E';blue='#34678F';pale='#B1C9CF';line='#DCE6E9'
        plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':ink,'ytick.color':ink,'xtick.color':gray,'axes.unicode_minus':False})
        def text(x,y,v,size=12,col=ink,heavy=False):
            fig.text(x,y,v,fontproperties=bold if heavy else reg,size=size,color=col)
        def export(path):
            buf=io.BytesIO();fig.savefig(buf,format='png',dpi=145,facecolor='white');plt.close(fig)
            if save:
                with path.open('xb') as f:f.write(buf.getvalue())
            return buf.getvalue()
        def style(ax):
            for sp in ax.spines.values():sp.set_visible(False)
            ax.tick_params(length=0,pad=7);ax.grid(axis='x',color=line,linewidth=.8);ax.set_axisbelow(True)
        fig=plt.figure(figsize=(14.4,7.2))
        text(.033,.912,'增驱提前三拍，哪些起点真正获得了安全净空？',21,heavy=True)
        text(.033,.853,'48 个独立布局，每个布局包含两个镜像起点。每个起点重复六种固定干预，全部使用冻结策略。',12,gray)
        text(.033,.760,'A    全部 96 个起点',14,heavy=True)
        n=z['tables']['original_rear']['n']
        text(.596,.760,f'B    原控制后碰的 {n} 个起点',14,heavy=True)
        legend=[('safe','安全到达',green),('short','已到达但净空不足',pale),('front','前碰',orange),('rear','后碰',blue),('other','超时或越界',gray)]
        for j,(x,w,label) in enumerate([(.169,.374,'all'),(.597,.362,'original_rear')]):
            panel=z['tables'][label];m=panel['n'];ax=fig.add_axes([x,.247,w,.462]);style(ax)
            left=np.zeros(6);ps=np.arange(6)
            for key,title,col in legend:
                vals=np.array(panel[key]) if key!='other' else np.add(panel['timeout'],panel['boundary'])
                ax.barh(ps,vals,height=.63,left=left,color=col)
                for i,num in enumerate(vals):
                    if num and num>=m*.055:ax.text(left[i]+num/2,i,str(num),ha='center',va='center',size=10.5,color=ink if col==pale else 'white',weight='bold')
                left+=vals
            assert np.all(left==m)
            ax.set(xlim=(0,max(1,m)),ylim=(5.5,-.5))
            ax.set_xticks(sorted(set([0,*[int(round(m*k/4)) for k in range(1,5)]])))
            ax.set_yticks(ps,NAMES if j==0 else ['']*6,fontproperties=reg,size=11)
            if j==0:ax.get_yticklabels()[2].set_color(green)
            for y in [.5,3.5]:ax.axhline(y,color=line,lw=.85)
        for k,(key,label,col) in enumerate(legend):
            if k==4 and not (sum(z['tables']['all']['timeout'])+sum(z['tables']['all']['boundary'])):continue
            x=[.169,.307,.52,.634,.738][k]
            fig.add_artist(Rectangle((x,.137),.012,.022,facecolor=col,transform=fig.transFigure));text(x+.018,.136,label,11,gray)
        text(.033,.055,'两阶段方案从 3.6 秒开始减驱。安全到达要求全程净空至少 50 毫米，首次碰撞即终止。较小色块的数字见配对表。',10.8,gray)
        first=export(FIG)
        fig=plt.figure(figsize=(14.4,7.2))
        text(.033,.912,'镜像漂移与两个决策时点的风险预测',21,heavy=True)
        text(.033,.853,'左图比较同一转向扰动在两种续行方式下的实测纵移。右图只用独立留出的 24 对镜像起点。',12,gray)
        text(.033,.758,'A    2.8 秒时相对原两阶段的纵移差',14,heavy=True)
        text(.548,.758,'B    净空变化的平均绝对误差',14,heavy=True)
        a=fig.add_axes([.15,.288,.305,.395]);b=fig.add_axes([.658,.288,.292,.395])
        for ax in (a,b):style(ax)
        def bars(ax,mat,labels,captions,start,shift):
            v=np.array(mat,float);low=min(0,float(np.nanmin(v))) if np.isfinite(v).any() else 0.
            high=max(0,float(np.nanmax(v))) if np.isfinite(v).any() else 1.
            span=max(1.,high-low);ax.set(xlim=(low-(.20*span if low<0 else 0),high+.23*span),ylim=(3.58,-.58))
            ax.set_yticks(range(4),labels,fontproperties=reg,size=11)
            for i,(col,cap) in enumerate(zip([blue,green],captions)):
                y=np.arange(4)+(-.165 if i==0 else .165)
                ax.barh(y,v[:,i],height=.275,color=col)
                for u,z0 in zip(y,v[:,i]):
                    if np.isfinite(z0):ax.text(z0+(.017 if z0>=0 else -.017)*span,u,f'{z0:.2f}',va='center',ha='left' if z0>=0 else 'right',size=10,color=col)
                    else:ax.text(0,u,'—',va='center',color=col)
                xx=start+i*shift
                fig.add_artist(Rectangle((xx,.183),.012,.022,facecolor=col,transform=fig.transFigure));text(xx+.018,.182,cap,11,gray)
        mat=[]
        for side in ['positive','negative']:
            for row in z['mechanics']['motion'][side]:
                mat.append([row[k]['q'][1][2][0] if row[k]['n'] else None for k in ('rep','auto')])
        bars(a,mat,['正侧 · 负转','正侧 · 正转','负侧 · 负转','负侧 · 正转'],['固定命令续行','网络自主续行'],.15,.165)
        mat=[[z['risk'][t]['metrics'][m]['mae'] for t in ['early','late']] for m in MODES]
        bars(b,mat,TITLES,['0.2 秒判断增驱','3.6 秒判断减驱'],.617,.173)
        text(.033,.096,'两图单位均为毫米。左图先在每个起点内相减，再取中位数。正负侧按前方行人初始位置划分。右图误差越小越好。',10.8,gray)
        text(.033,.045,'预测只读取决策前的观测，未用于控制。连续误差只计有效观测，缺测在方向判定中计为平局。',10.8,gray)
        return first,export(FIG2)
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);guard()
        q=s.end('check');assert q['state']=='AUDIT_PASS'
        draw(q)
