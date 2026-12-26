"""Read back T1124 resource, identity, matched-case and denominator evidence. No environment calls."""
from pathlib import Path
import json,math,statistics as stat,subprocess
import t1091_r1_exporter as x
O=x.RUNS/'t1124_two'
A=O/'analysis'
def read_files(g):
    retired=[]
    def identity(r):
        p,t=int(r['pid']),int(r['ticks'])
        path=Path('/proc')/str(p)/'stat'
        if path.exists():assert int(path.read_text().rsplit(')',1)[1].split()[19])!=t
        if [p,t] not in retired:retired.append([p,t])
    service=x.read(O/'SERVICE.json')
    exit=x.read(O/'SERVICE_EXIT.json')
    assert exit['service_identity']==service and exit['service']['Result']=='success' and exit['service']['MainPID']=='0'
    identity(service);identity(exit)
    assert subprocess.check_output(['systemctl','--user','show',service['unit'],'-p','ActiveState','--value'],text=True).strip()=='inactive'
    auth=x.read(x.DOC/'T1124_TWO_AUTH.json')
    assert service['pre_sha']==x.sha(x.DOC/'T1124_TWO_AUTH.json')
    identity(auth['registrar']);identity(x.read(x.DOC/'T1124_TWO_PRECHECK_FAILURE.json'))
    for role in ['zero','verify']:
        r=x.read(O/role/'RESOURCE.json')
        identity(r['parent'])
        assert r['cpu']==14 and r['waits']==0
    assert x.read(O/'zero/RESULT.json')==x.read(O/'verify/RESULT.json')
    assert x.read(O/'zero/RESULT.json')['cards']==x.read(x.RUNS/'t1111_early/zero/RESULT.json')['cards']
    stats=[]
    for d in (O/'physical',O/'cold/fresh'):
        st=x.read(d/'SAMPLING.json')
        assert st['ledger_sha256']==x.sha(d/'ISOLATION.jsonl') and st['cpus']==auth['cpu']
        rows=[json.loads(y) for y in (d/'ISOLATION.jsonl').read_text().splitlines()]
        assert rows[0]['event']=='monitor' and rows[0]['cpu']==14 and rows[-1]['event']=='complete'
        assert st['samples']==rows[-1]['samples'] and st['overlap_samples']==rows[-1]['overlap_samples']
        assert st['pauses']==sum(r['event']=='stop_sent' for r in rows)
        assert st['resumes']==sum(r['event']=='continue_sent' for r in rows)
        assert not any(r['event']=='monitor_move' for r in rows)
        def match(r,path):
            u=x.read(path/'START.json')
            assert u['cpu']==[r['cpu']] and u['pid']==r['pid'] and int(u['ticks'])==int(r['ticks'])
            identity(u)
        match(rows[0],d)
        counts=0
        for i in range(16):
            g.check()
            slot=d/f'slot{i}'
            begin,finish=[r for r in rows if r.get('slot')==i and r['event'] in ('spawn','exit')]
            assert begin['event']=='spawn' and finish['event']=='exit' and finish['code']==0
            assert begin['cpu']==auth['cpu'][i] and begin['ns']<finish['ns']
            match(begin,slot);match(finish,slot)
            v=x.read(slot/'RESULT.json')
            assert 0<v['steps']<=7200
            if d.name=='physical':
                assert (slot/'steps.u8').read_bytes()==b'1'*v['steps']
                assert len(v['costs'])==4 and sum(v['costs'].values())==v['steps']
            counts+=v['steps']
        assert counts==x.read(O/'physical/END.json')['steps']<=auth['cap']
        stats.append(st)
    for f in ('PLAN.json','RESULT.json','INDEPENDENT.json'):identity(x.read(A/f))
    q=x.read(A/'INDEPENDENT.json')
    for rel,sha in q['sha'].items():assert x.sha(A/rel)==sha
    assert q['status']=='PASS_RECOMPUTATION'
    case=x.read(A/'CASES.json');pairs=x.read(A/'PAIRS.json')
    rear=[n for n,v in case.items() if v['B0']['hit']==1]
    front=[n for n,v in case.items() if v['B0']['hit']==0]
    assert all({n for n,v in case.items() if v[a]['hit']==0}==set(front) for a in ('B4','H','R'))
    advanced={n:2*(case[n]['B0']['steps']-case[n]['H']['steps']) for n in front}
    assert min(advanced.values())>0
    h=[case[n]['H'] for n in rear]
    delays=[2*(v['H']['first'][1]-v['B4']['first'][1]) for n,v in case.items() if n in rear]
    threshold={n:{'delta':row['H-B0']['G'],'common_proximity':row['H-B0']['common_proximity'],
                  'steps':case[n]['H']['steps']} for n,row in pairs.items() if row['H-B0']['safe']}
    assert all(pairs[n]['H-B0']['tail_steps']==0 and case[n]['B0']['hit']==None and case[n]['H']['hit']==None for n in threshold)
    def triple(z):return [min(z),stat.median(z),max(z)]
    item=dict(H_original_rear_min_mm=triple([v['mins'][1] for v in h]),
       H_original_rear_first_ms=triple([2*v['first'][1] for v in h]),H_minus_B4_first_ms=triple(delays),
       H_front_contact_earlier_ms=advanced,H_front_advance_range_median_ms=triple(list(advanced.values())),
       R_residual=[n for n,v in case.items() if v['R']['hit']==1],threshold_pairs=threshold,
       H_over_B0_original_rear_G=triple([pairs[n]['H-B0']['G'] for n in rear]),
       H_over_B0_original_rear_common=triple([pairs[n]['H-B0']['common'] for n in rear]),
       H_over_B0_original_rear_tail_proximity=triple([pairs[n]['H-B0']['tail_proximity'] for n in rear]),
       original_rear_families=len({n.split('-W')[0] for n in rear}),R_gt_H=sum(p['R-H']['G']>1e-10 for p in pairs.values()))
    gpu=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
    assert str(x.read(A/'RESULT.json')['pid']) not in gpu.split()
    x.write(A/'VERIFIED.json',dict(status='PASS',retired=retired,ledger=stats,derived=item,other_gpu_processes=len(gpu.split()),resources=g.stats(),**x.identity(),**x.BASE))
    print(len(retired),item)
if __name__=='__main__':
    with x.locked():read_files(x.Guard())
