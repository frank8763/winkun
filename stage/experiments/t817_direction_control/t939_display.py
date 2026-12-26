"""Post-audit display of paired exposure and control outcomes, zero simulation."""
from t905_panel import *
import os,numpy as np,fcntl
from pathlib import Path
import t913_pilot as pilot
guard=pilot.guard
src=fixed.RUNS/'t939_escape_trial'
dst=fixed.RUNS/'t939_display'
def build():
    guard();check_receipt(src/'LOCAL_READBACK.json')
    a=read(src/'audit/RESULT.json')
    assert a['state']=='AUDIT_PASS' and not a['missing']
    dst.mkdir();pilot.OUT=dst
    prior=fixed.RUNS/'t936_crowd'
    check_receipt(prior/'LOCAL_READBACK.json')
    report={}
    def measure(ep):
        guard()
        a=np.fromfile(ep/'physics.f64','<f8').reshape(-1,17)
        assert fixed.sha(ep/'physics.f64')==read(ep/'DONE.json')['hashes']['physics.f64']
        human=a[:,7:].reshape(-1,5,2)
        rel=human-a[:,None,:2]
        near=np.linalg.norm(rel,axis=2)<1.5
        inward=(np.diff(human,axis=0)*rel[1:]).sum(axis=2)<0
        simultaneous=(near[1:]&inward).sum(1)>=2
        return dict(max_near=int(near.sum(1).max()),multi_steps=int(np.count_nonzero(near.sum(1)>=2)),
                    multi_inward_steps=int(simultaneous.sum()),contacts=read(ep/'DONE.json')['contacts'],
                    stopped_s=read(ep/'DONE.json').get('stopped_s'))
    report['T936_case2']=measure(prior/'measure/slot2/2')
    for phase,n in [('train',64),('test',80)]:
        for path in sorted((src/phase).glob('slot*/*/DONE.json')):
            item=read(path);name=phase+'/'+item['arm']+'/'+item['key']+'/'+path.parent.name
            assert name not in report
            report[name]=measure(path.parent)
        assert sum(s.startswith(phase+'/') for s in report)==n
    assert all(item['max_near']<=1 for key,item in report.items() if key.startswith('test/'))
    write(dst/'NEAR.json',report)
    os.environ.update(MPLBACKEND='Agg',MPLCONFIGDIR=str(dst/'cache'))
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    fp=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    ink='#153348';gray='#4c6474';green='#08785e';red='#bc4729';blue='#315d9e'
    fig=plt.figure(figsize=(12,7.3))
    def label(x,y,v,z=11,c=ink):fig.text(x,y,v,fontproperties=fp,fontsize=z,color=c)
    label(.055,.93,'什么时候停车，什么时候继续走？',19)
    label(.055,.873,'上图为同初态训练探针，曲线显示车辆沿初始朝向的位移。下表为 16 个新起点的独立测试。',11,gray)
    for i,title in enumerate(['前方横穿   •   训练起点 00front','后侧逼近   •   训练起点 00rear']):
        ax=fig.add_axes([.075+.485*i,.565,.38,.215])
        ax.set_title(title,fontproperties=fp,color=ink,pad=10)
        for j,lab,color in [(0,'制动',blue),(1,'直行',green)]:
            path=src/'train'/f'slot{i}'/str(j)
            v=read(path/'DONE.json')
            assert v['key']==('00rear' if i else '00front')
            b=np.fromfile(path/'physics.f64','<f8').reshape(-1,17)
            with np.load(path/'trace.npz') as z:y=b[:,0]-z['poses'][0,0]
            t=np.arange(1,len(y)+1)*.002
            ax.plot(t,y,color=color,lw=2,label=lab+('到达' if v['outcome']=='arrival' else '碰撞'))
            ax.scatter(t[-1],y[-1],marker='x' if v['contacts'] else 'o',s=60,color=red if v['contacts'] else color,zorder=4)
        ax.set_xlim(0,40);ax.set_ylim(-.14,2.85)
        ax.set_xlabel('时间（秒）',fontproperties=fp);ax.set_ylabel('推进（米）',fontproperties=fp)
        ax.spines[['top','right']].set_visible(False);ax.tick_params(colors=gray)
        ax.grid(alpha=.13);ax.legend(prop=fp,loc='upper left',frameon=False)
    names=['prior','return_live','return_mem','safe_live','safe_mem']
    labels=['冻结 T934','回报 · 只用当前跟踪','回报 · 加遮挡记忆','安全 · 只用当前跟踪','安全 · 加遮挡记忆']
    keys=sorted(a['items']['prior'],key=lambda k:(k.endswith(('rear','slantR')),k))
    ax=fig.add_axes([.245,.123,.634,.254]);ax.set_xlim(-.5,15.5);ax.set_ylim(-.5,4.5);ax.axis('off')
    label(.335,.413,'前方横穿  /  8 项',12);label(.652,.413,'后侧逼近  /  8 项',12)
    for i,(name,lab) in enumerate(zip(names,labels)):
        ax.text(-.8,4-i,lab,fontproperties=fp,color=ink,ha='right',va='center')
        for j,k in enumerate(keys):
            v=a['items'][name][k]['outcome']
            ax.text(j,4-i,dict(arrival='达',collision='撞',timeout='超',boundary='界')[v],fontproperties=fp,color='white',ha='center',va='center',bbox=dict(facecolor=green if v=='arrival' else red,edgecolor='none',boxstyle='round,pad=.4'))
        ax.text(15.9,4-i,str(a['counts'][name]['arrival'])+'/16',va='center',color=ink)
    ax.axvline(7.5,color=gray,alpha=.5)
    label(.055,.05,'每格为一次固定测试。只关闭新增记忆的组仍保留原策略历史。训练探针不计入独立测试成绩。',10,gray)
    guard();fig.savefig(dst/'ESCAPE.png',dpi=130);plt.close(fig)
    receipt([Path(__file__).resolve(),src/'LOCAL_READBACK.json',prior/'LOCAL_READBACK.json',dst/'NEAR.json',dst/'ESCAPE.png'],dst/'LOCAL_READBACK.json')
if __name__=='__main__':
    with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);build()

