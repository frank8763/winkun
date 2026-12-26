from t1168_io import *
from t1165_compare import match
def run():
    out=start('RESULT')
    a,b=[load(out/(role+'.json')) for role in ('MAIN','INDEPENDENT')]
    assert not b['read_main'] and b['wall_ns']<load(out/'MAIN_START.json')['wall_ns']
    stat=dict(numeric=0,exact=0,max_error=0.,main=sha(out/'MAIN.json'),independent=sha(out/'INDEPENDENT.json'))
    f=b['findings']
    match(a['findings'],f,stat)
    vs=list(f['table'].values())
    assert len(vs)==207 and len(f['core'])==176
    jobs=sorted([n,int(k)] for k,d in f['table'].items() for n in d['starts'])
    assert len(jobs)==len(set(map(tuple,jobs)))<=414
    planned=[d for d in vs if d['starts']]
    old=[z for d in vs for z in d['old']]
    bound=max(max(f['core'].values()),max(z if z<=.055 else d['vertex'] for d in vs for z in d['old']))
    assert bound<=.055 and sum(z>.055 for z in old)==len(jobs)
    finish(out,'RESULT','PRECHECK_ONLY',comparison=stat,assignments=len(jobs),prior_sufficient=len(old)-len(jobs),
           active_vertices=len(planned),active_starts=len(set(n for n,k in jobs)),non_corner_max=max(f['core'].values()),
           prior_worst=max(old),projected_worst=bound,physical_evidence=False,read_dev=0,
           coverage_collection_eligible=bool(jobs and max(old)>.059487946491457305 and bound<.059487946491457305))
if __name__=='__main__':run()
