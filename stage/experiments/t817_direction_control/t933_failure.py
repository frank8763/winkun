"""Post-hoc all-pedestrian analysis. Separate process for the direct raw checks."""
from t933_crowd import *
root=fixed.RUNS/'t933_failure'
def report(cold):
    rows={};profiles=[]
    for name in ('t930_crowd','t933_crowd'):
        guard();folder=fixed.RUNS/name
        t.check_receipt(folder/'LOCAL_READBACK.json')
        ep=folder/'measure/slot2/2';z=np.load(ep/'trace.npz')
        a=np.fromfile(ep/'physics.f64','<f8').reshape(-1,17)
        ix=np.arange(265,len(z['states']))
        assert np.array_equal(z['poses'][ix],a[ix*100-1,:3])
        gap=a[:,7:].reshape(-1,5,2)-a[:,None,:2]
        dist=np.linalg.norm(gap,axis=2)
        drift=np.linalg.norm(a[26499:,:2]-a[26499,:2],axis=1)
        if cold:
            hits=np.array([np.bincount(z['ids'][k].astype(int)+1,minlength=6)[1:] for k in ix])
            drift=np.array([math.dist(v[:2],a[26499,:2]) for v in a[26499:]])
            for j in range(5):
                guard()
                np.testing.assert_allclose([math.dist(v[:2],v[7+2*j:9+2*j]) for v in a],dist[:,j],rtol=0,atol=1e-12)
        else:hits=np.stack([(z['ids'][ix]==j).sum(1) for j in range(5)],axis=1)
        rows[name]=dict(n=len(a),contact=read(ep/'DONE.json')['contacts'],from53=int(len(ix)),max_drift_mm=round(float(drift.max())*1000,6),min_beams=hits.min(0).tolist(),last_beams=hits[-1].tolist(),
            visible=(hits>0).sum(0).tolist(),min_center=dist.min(0).round(6).tolist(),terminal=dist[-1].round(6).tolist(),braking=int((z['actions'][ix,0]==-1.).sum()))
        profiles.append((a,dist,z['actions']))
    if cold:return rows
    os.environ.update(MPLBACKEND='Agg',MPLCONFIGDIR=str(root/'cache'))
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    fig,axs=plt.subplots(2,2,figsize=(11,6.8))
    fig.subplots_adjust(left=.094,bottom=.14,top=.79,right=.965,hspace=.37,wspace=.22)
    ink='#143449';grey='#466477';green='#00765e';red='#b34426'
    def note(x,y,v,size=12,col=ink):fig.text(x,y,v,fontproperties=font,fontsize=size,color=col)
    note(.055,.92,'五人案例 2   |   制动减少后，接触对象从 2 号变成 4 号',19)
    note(.055,.855,'同一批行人，同一时钟。竖线为第 53 秒，此后旧策略几乎静止，新策略移动约 38 厘米。',11,grey)
    for (a,dist,u),col,label,ls in zip(profiles,[red,green],['T928 NN','T931 safeNN'],['--','-']):
        ts=np.arange(1,len(a)+1)*.002
        for j,ax in enumerate(axs.ravel()):
            if j==0:x=np.arange(len(u))*.2;y=u[:,0]
            else:x=ts;y=dist[:,[0,2,3,4][j]]
            ax.plot(x,y,ls,color=col,label=label,lw=2)
            ax.scatter(x[-1],y[-1],color=col,s=25,zorder=5)
    for j,ax in enumerate(axs.ravel()):
        ax.set_title(['驱动指令','距 2 号中心（米）','距 3 号中心（米）','距 4 号中心（米）'][j],fontproperties=font,fontsize=12,color=ink)
        ax.axvline(53,lw=1,color=grey,alpha=.55,ls=':')
        ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.17)
        ax.set_xlim(44,67);ax.set_ylim((-.1,3.5) if j else (-1.2,1.2))
        if j>=2:ax.set_xlabel('仿真时间（秒）',fontproperties=font)
    axs[0,0].legend(frameon=False,loc='upper right')
    note(.055,.033,'圆点为各轨迹终点。中心距未扣除车身和行人半径，碰撞对象以仿真器接触记录判定。',10,grey)
    fig.savefig(root/'PEOPLE.png',dpi=135)
    return rows
def main(role):
    guard();assert end('audit')['state']=='AUDIT_PASS'
    if role=='prepare':
        root.mkdir();write(root/'SCOPE.json',dict(sha=fixed.sha(Path(__file__)),physics=0,updates=0,case=2,start=53,scope='descriptive only, all 5 humans'))
        return
    assert read(root/'SCOPE.json')['sha']==fixed.sha(Path(__file__))
    if role=='close':
        assert read(root/'audit/END.json')['state']=='PASS'
        t.receipt([Path(__file__),*sorted(f for f in root.rglob('*') if f.is_file())],root/'LOCAL_READBACK.json');return
    def execute():
        rows=report(role=='audit')
        if role=='audit':
            assert read(root/'measure/END.json')['state']=='PASS' and read(root/'measure/RESULT.json')==rows
            return dict(state='AUDIT_PASS',rows=rows)
        return rows
    print(l.record(root/role,execute))
if __name__=='__main__':
    guard()
    with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);main(sys.argv[1])
