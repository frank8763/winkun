from collections import Counter
from t1162_control import start,finish,load,sha
from t1165_compare import match
def run():
    out=start('RESULT')
    a,b=[load(out/(name+'.json')) for name in ('MAIN','INDEPENDENT')]
    assert b['read_main'] is False and b['wall_ns']<load(out/'MAIN_START.json')['wall_ns']
    stat=dict(numeric=0,exact=0,max_error=0.,cold_first=True,main=sha(out/'MAIN.json'),independent=sha(out/'INDEPENDENT.json'))
    match(a['findings'],b['findings'],stat)
    f=a['findings']
    t=f['table']
    assert len(t)==len({tuple(v['a']) for v in t.values()})==176 and set(map(int,t))==set(range(176))
    radius=load(out/'REGISTRATION.json')['source']['radius']
    bound=max(v['worst'] for v in t.values())
    assert bound<radius and min(f['det'].values())>0 and len(f['det'])==44
    designs=Counter()
    speeds=Counter()
    pairs=set()
    for key,z in t.items():
        assert len({n.split('-V')[0] for n in z['starts'] if n.endswith('V0')})==2
        for n in z['starts']:
            designs[n,z['t']]+=1
            speeds[n[-2:]]+=1
            pairs.add((f['hist'][n],key))
    assert set(designs.values())=={4} and len(designs)==143 and len(pairs)==572
    assert speeds==dict(V0=352,V1=176,V2=44) and {n for n,tile in designs}==set(f['hist'])
    finish(out,'RESULT','PASS_DESIGN_ONLY',comparison=stat,planned_by_speed=dict(speeds),arms=len(pairs),
           histories=len(f['hist']),groups=len(designs),within_block_pairs=6*len(designs),
           max_radius_needed=bound,margin=radius-bound,minimum_abs_det=min(f['det'].values()),
           old_single_disk_cells=sum(bool(z['old']) for z in t.values()),proposed_centers=len(t),
           design_only=True,actual_new_complete=0,actual_coverage='NOT_MEASURED',
           coverage_collection_eligible=True,training_authorized=False)
if __name__=='__main__':run()
