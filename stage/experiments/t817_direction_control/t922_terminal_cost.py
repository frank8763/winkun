"""Post-hoc cost unit test on frozen traces, no optimizer or simulation."""
import t922_shadow as s
from t922_shadow import *
root=fixed.RUNS/'t922_terminal_cost'
def absorbing_cost(exposure,steps,hit,horizon=22000):
    """On contact the unused tail is an absorbing failure for exposure accounting."""
    assert 0<steps<=horizon and 0<=exposure<=steps/horizon
    return exposure+int(hit)*(horizon-steps)/horizon
def test(cold):
    for n in (1,500,12000,21999,22000):
        assert absorbing_cost(0,n,False)==0
        assert abs(absorbing_cost(n/22000,n,True)-1)<1e-12
        assert absorbing_cost(0,n,True)>=absorbing_cost(0,n,False)
    rows={}
    for name,i in read(AUTH)['cases']:
        guard()
        ep=fixed.RUNS/name/'measure'/f'slot{i}/0';row=read(ep/'DONE.json')
        a=np.fromfile(ep/'physics.f64','<f8').reshape(-1,17)
        assert fixed.sha(ep/'physics.f64')==row['hashes']['physics.f64']
        n=len(a);key=row['key'];raw=end('audit')['items'][key]['exposure']
        assert row['steps']==n and bool(a[-1,3])==(row['outcome']=='collision')
        if cold:
            mask=np.zeros(22000,dtype=bool);last=-1001
            for j in range(1,n):
                if not j%1000:guard()
                if j>=500 and math.dist(a[j,:2],a[j-500,:2])<.025:last=j
                if j-last<=1000 and math.dist(a[j,:2],a[j,9:11])<1.5 and (a[j,9:11]-a[j,:2])@(a[j,9:11]-a[j-1,9:11])<0:mask[j]=True
            assert mask.mean()==raw
            if a[-1,3]:mask[n:]=True
            cost=mask.mean()
        else:cost=absorbing_cost(raw,n,row['outcome']=='collision')
        rows[key]=dict(steps=n,raw=raw,corrected=round(float(cost),12),outcome=row['outcome'])
    return rows
def main(role):
    guard();t.check_receipt(OUT/'LOCAL_READBACK.json')
    if role=='prepare':
        root.mkdir()
        write(root/'SCOPE.json',dict(sha=fixed.sha(Path(__file__)),physics=0,updates=0,
            scope='Exploratory only. All eight T917 traces. Fill unused time after collision with unit exposure, test separately with explicit mask. No alteration to T922 or qualification.'))
        return
    assert fixed.sha(Path(__file__))==read(root/'SCOPE.json')['sha']
    if role=='close':
        assert read(root/'audit/END.json')['state']=='PASS'
        t.receipt([Path(__file__),*sorted(f for f in root.rglob('*') if f.is_file())],root/'LOCAL_READBACK.json')
        return
    def execute():
        rows=test(role=='audit')
        if role=='audit':
            assert read(root/'measure/END.json')['state']=='PASS' and read(root/'measure/RESULT.json')==rows
            return dict(state='AUDIT_PASS',rows=rows,physics=0,updates=0)
        return rows
    print(l.record(root/role,execute))
if __name__=='__main__':
    assert __debug__
    guard()
    with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);main(sys.argv[1])
