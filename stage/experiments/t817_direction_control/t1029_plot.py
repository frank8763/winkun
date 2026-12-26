"""Plot sealed I outcomes. Reader only, excluding the one new chart."""
import os,io,tempfile,fcntl
import numpy as np
from t1029_audit import s,D,R,OUT,guard
FIG=D/'T1029_COUPLING_SEQUENCE.png'
TITLES=['原控制','单拍增驱','等纵移负转','等纵移正转','持续增驱','先增后减','先增后减加负转','先增后减加正转']
def draw():
    z=s.end('check');assert z['state']=='AUDIT_PASS'
    with tempfile.TemporaryDirectory(dir=OUT) as cache:
        os.environ['MPLCONFIGDIR']=cache;os.environ['XDG_CACHE_HOME']=cache
        import matplotlib
        matplotlib.use('Agg')
        from matplotlib.font_manager import FontProperties
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle
        reg=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
        bold=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc')
        ink='#132F43';gray='#496778';green='#08796E';orange='#BE491E';blue='#3C6890';pale='#ABC5CD';line='#DEE6EA'
        plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':ink,'ytick.color':ink,'xtick.color':gray,'axes.unicode_minus':False})
        fig=plt.figure(figsize=(14.2,7.1))
        def text(x,y,v,size=12,col=ink,heavy=False):
            fig.text(x,y,v,fontproperties=bold if heavy else reg,size=size,color=col)
        text(.033,.914,'转向改变了多少纵移，分段驱动能否同时保护前后行人？',21,heavy=True)
        text(.034,.855,'I 组    /    64 个独立布局    /    每个布局 8 条完整轨迹    /    2,048 个同起始状态的短时机械对照窗口',12,gray)
        text(.034,.767,'A    首拍额外纵移（毫米）',14,heavy=True)
        text(.502,.767,'B    同一批起点的最终结局（个）',14,heavy=True)
        left=fig.add_axes([.131,.30,.277,.395]);right=fig.add_axes([.632,.205,.331,.5])
        for ax in [left,right]:
            for sp in ax.spines.values():sp.set_visible(False)
            ax.tick_params(length=0,pad=7)
            ax.grid(axis='x',color=line,linewidth=.8);ax.set_axisbelow(True)
        for i,(k,color) in enumerate([('minus',blue),('plus',green)]):
            vals=[z['mechanical'][k][n]['quantiles'][1][0] for n in ('front','diff','both')]
            y=np.arange(3)+(-.15 if not i else .15)
            left.barh(y,vals,height=.24,color=color)
            for a,b in zip(vals,y):left.text(a+.16,b,format(a,'.3f' if abs(a)<.1 else '.2f'),size=10.5,va='center',color=color)
        left.set(ylim=(2.52,-.52),xlim=(0,9.5),xticks=[0,2,4,6,8])
        left.set_yticks([0,1,2],['只改前轮转角','只改后轮差速','两项同时改'],fontproperties=reg,size=11.7)
        text(.135,.236,'负转向扰动',11.2,blue,True);text(.262,.236,'正转向扰动',11.2,green,True)
        m=z['tables']['all'];offset=np.zeros(8)
        for j,(k,label,col) in enumerate([('safe','安全到达',green),('insufficient','到达但净空不足',pale),('front','前碰',orange),('rear','后碰',blue),('other','超时或越界',gray)]):
            vals=np.array(m[k]);right.barh(np.arange(8),vals,left=offset,height=.64,color=col)
            for i,n in enumerate(vals):
                if n>=4:right.text(offset[i]+n/2,i,str(n),ha='center',va='center',size=10,color=ink if col==pale else 'white',weight='bold')
            offset+=vals
            if j<4 or any(vals):
                x=[.504,.596,.758,.830,.895][j]
                fig.add_artist(Rectangle((x,.135),.011,.021,facecolor=col,transform=fig.transFigure))
                text(x+.015,.134,label,10.1,gray)
        assert all(offset==64)
        right.set(xlim=(0,64),ylim=(7.5,-.5),xticks=[0,16,32,48,64])
        right.set_yticks(range(8),TITLES,fontproperties=reg,size=11.1)
        for y in [1.5,3.5]:right.axhline(y,color=line,linewidth=.9)
        text(.033,.133,'机械对照固定驱动输入。每个柱表示 64 个布局的配对中位数。',10.3,gray)
        text(.033,.067,'等纵移只约束 0.8 至 1.0 秒的端点。安全到达要求全程净空至少 50 毫米。首次碰撞即终止。少于 4 例的色块省略数字，完整计数见报告。',10.6,gray)
        buf=io.BytesIO();fig.savefig(buf,format='png',dpi=165,facecolor='white');plt.close(fig)
        with FIG.open('xb') as fp:fp.write(buf.getvalue())
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);guard();draw()
