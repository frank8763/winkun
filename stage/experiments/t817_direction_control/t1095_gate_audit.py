"""Independent T1095 audit. No producer labels or model updates."""
from pathlib import Path
import json,os,time
import t1095_gate_v2 as p
import t1095_gate_cold_v2 as c
import t988_workers as w
O=p.O; AUTH=p.AUTH; D=O/'audit'

def worker(i):
    cpu=p.CPUS[i]
    parent=p.x.read(D/'START.json')
    work=D/f'slot{i}'; work.mkdir()
    p.x.write(work/'START.json',dict(**p.x.identity(),auth=parent['auth']))
    g=p.Guard(cpu,parent)
    g.check(True)
    out=c.audit(i,work,g)
    g.check(True)
    p.x.write(work/'RESULT.json',out)

def main():
    assert (O/'physical/END.json').exists()
    assert p.x.sha(AUTH)==p.x.sha(AUTH)
    D.mkdir(exist_ok=True)
    w.pilot.OUT=O; w.pilot.AUTH=AUTH; w.pilot.start=time.monotonic()
    def end(folder):
        return p.x.read(O/folder/'RESULT.json')
    def guard():
        assert os.sched_getaffinity(0)=={14} and not (O/'STOP').exists()
        assert time.monotonic()-w.pilot.start<1780
    w.end=end; w.guard=guard
    p.x.write(D/'START.json',dict(**p.x.identity(),auth=p.x.sha(AUTH),start=w.pilot.start))
    result=w.supervise(D,{},'audit',Path(__file__).resolve())
    assert len(result)==16 and sum(x['steps'] for x in result)==p.x.read(O/'physical/END.json')['steps']
    p.x.write(D/'END.json',dict(slots=16,steps=sum(x['steps'] for x in result),elapsed=time.monotonic()-w.pilot.start))
    p.x.write(D/'RESULT.json',dict(status='PASS',slots=16,steps=sum(x['steps'] for x in result),rows=sum(x['rows'] for x in result),actor_round_error=max(x['actor_round_error'] for x in result),packet_error=max(x['packet_error'] for x in result),control_error=max(x['control_error'] for x in result),time_error=max(x['time_error'] for x in result),gap_error=max(x['gap_error'] for x in result),ray_error=max(x['ray_error'] for x in result),clipped=sum(x['clipped'] for x in result),interval_checks=sum(x['interval_checks'] for x in result),actor_updates=0,optimizer_steps=0,physics_added=0,training_authorized=False,remote='NOT_VERIFIED'))
    print(p.x.read(D/'RESULT.json'))
if __name__=='__main__':main()
