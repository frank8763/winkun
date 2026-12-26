"""Finish the missing figure using the verified zero cell and original table."""
from t1139_finish import x,O,E,D,rel,verify,get,retired,run,BASE,check,FAIL
import os,sys
def continue_plan(g,stack):
    assert not list(O.glob('windows.*')) and not (O/'FIGURE.json').exists()
    files=[FAIL,O/'FIGURE_PLAN.json',D/'T1139_FIGURE_CONTINUATION.md',E/'t1139_finish.py',E/'t1139_plot_continue.py']
    files+=list(q for q in (O/'matplotlib').rglob('*') if q.is_file())
    x.write(O/'PLOT_CONTINUATION.json',dict(pins={rel(f):x.sha(f) for f in files},seconds=120,**x.identity(),**BASE))
def plot(g,stack):
    p=get('PLOT_CONTINUATION');retired(p);verify(p['pins'],g)
    assert not list(O.glob('windows.*')) and not (O/'FIGURE.json').exists()
    x.write(O/'PLOT_START.json',dict(plan=x.sha(O/'PLOT_CONTINUATION.json'),**x.identity(),**BASE))
    os.environ.update(MPLCONFIGDIR=str(O/'matplotlib_continue'),MPLBACKEND='Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from xml.etree import ElementTree
    from PIL import Image
    z=get('INDEPENDENT')['profiles']['all'];s=get('SUFFIX_INDEPENDENT')['stats']
    contact=[z['6_'+k] for k in ['lag','grid','start','timely']]
    assert s['mixed']['full']+s['mixed']['partial']==z['J']==230 and 'late' not in s['mixed']
    s['mixed']['late']=0
    margins=[[s[k][j] for j in ['full','partial','late']] for k in ['common','target','mixed']]
    assert sum(contact)==z['C']==125 and all(sum(v)==z['J']==230 for v in margins)
    fig=plt.figure(figsize=(11.6,6.8),facecolor='white')
    ink='#132F42';muted='#475E71';blue='#146A8D';green='#007D6C';orange='#BC4F2D';gold='#E6B751';pale='#E4ECF0'
    def label(x,y,s,size=11,c=ink,bold=False,ha='left'):
        fig.text(x,y,s,fontsize=size,color=c,fontweight='bold' if bold else 'normal',ha=ha,va='center')
    def box(x,y,w,h,c):
        fig.add_artist(Rectangle((x,y),w,h,facecolor=c,edgecolor='none',transform=fig.transFigure))
    def bar(x,y,w,h,vals,colors):
        for i,(n,color) in enumerate(zip(vals,colors)):
            if n:
                dx=n*w/sum(vals);box(x,y-h/2,dx,h,color)
                label(x+dx/2,y,str(n),10.4,ink if color in [gold,pale] else 'white',True,'center')
                x+=dx
    label(.045,.934,'When does a positive label arrive in time?',20,ink,True)
    label(.045,.874,'A useful window starts at least 200 ms before either clearance first falls below 50 mm. Each window spans 600 ms.',11,muted)
    box(.045,.823,.91,.002,pale)
    label(.045,.774,'A    Contact labels from decision 6 onward',13,ink,True)
    label(.955,.774,'125 contacts',11,muted,True,'right')
    bar(.045,.684,.91,.079,contact,[orange,blue,gold,green])
    for i,(name,detail,color) in enumerate([('Contact lags by >400 ms','Even continuous timing fails',orange),
            ('No decision tick','Feasible between ticks',blue),('Start too late','Eligible tick before k=6',gold),('Timely','Includes partial windows',green)]):
        x0=[.045,.322,.544,.754][i]
        box(x0,.592,.011,.018,color);label(x0+.018,.602,name,10.2,ink,True);label(x0,.556,detail,9.8,muted)
    box(.045,.511,.91,.002,pale)
    label(.045,.461,'B    First-breach labels by continuation rule',13,ink,True)
    label(.955,.461,'230 first breaches',11,muted,True,'right')
    for col,x0,word in [(green,.362,'Timely, complete'),(gold,.564,'Timely, partial'),(orange,.747,'Less than 200 ms')]:
        box(x0,.392,.012,.018,col);label(x0+.018,.401,word,10,muted)
    for i,(name,row) in enumerate(zip(['Both from k=6','Frozen continuation only','Both from k=5 (mixed)'],margins)):
        y=.326-.078*i;label(.045,y,name,11,ink,i==1);bar(.313,y,.642,.055,row,[green,gold,orange])
    label(.045,.093,'Frozen continuation starts at k=5 for the original arm and k=6 for the drive-hold arm. Mixed includes future interventions.',9.8,muted)
    label(.045,.048,'Eight seen TRAIN families. Counts describe label availability on related trajectories. Predictions and policy gains remain untested.',9.8,muted)
    check(g)
    for ext in ['png','svg']:
        with (O/('windows.'+ext)).open('xb') as f:fig.savefig(f,format=ext,dpi=132,metadata={'Creator':'Stage T1139'})
    plt.close(fig);ElementTree.parse(O/'windows.svg')
    with Image.open(O/'windows.png') as im:wh=im.size;im.verify()
    x.write(O/'FIGURE.json',dict(contact=contact,margins=margins,plan=x.sha(O/'PLOT_CONTINUATION.json'),start=x.sha(O/'PLOT_START.json'),resolution=list(wh),
        png=x.sha(O/'windows.png'),svg=x.sha(O/'windows.svg'),resources=g.stats(),**x.identity(),**BASE))
    print(wh,x.sha(O/'FIGURE.json'))
if __name__=='__main__':run({'plan':continue_plan,'draw':plot}[sys.argv[1]])
