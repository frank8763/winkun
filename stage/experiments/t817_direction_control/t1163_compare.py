"""Check two independently produced diagnostics without opening source samples."""
from math import sqrt,isfinite,ceil
from t1162_control import load,start,finish,sha

def compare(a,b,stat,path='findings'):
    assert type(a) is type(b),(path,type(a),type(b))
    if isinstance(a,dict):
        assert a.keys()==b.keys(),(path,a.keys()^b.keys())
        for k in a:compare(a[k],b[k],stat,path+'/'+k)
    elif isinstance(a,list):
        assert len(a)==len(b),path
        for i,(x,y) in enumerate(zip(a,b,strict=True)):compare(x,y,stat,path+'/'+str(i))
    elif isinstance(a,float):
        gap=abs(a-b)
        assert isfinite(a) and isfinite(b) and gap<=1e-9,(path,a,b)
        stat['floats']+=1
        if gap>stat['max_error']:stat.update(max_error=gap,max_path=path)
    else:
        assert a==b,path
        stat['exact_leaves']+=1

def run():
    out=start('RESULT')
    a=load(out/'MAIN.json')
    b=load(out/'INDEPENDENT.json')
    assert b['wall_ns']<load(out/'MAIN_START.json')['wall_ns']
    assert b['read_main'] is False and b['status']=='COLD_COMPLETE'
    assert a['status']=='JOINT_DIAGNOSTIC_COMPLETE'
    assert a['counts']==b['counts']==[2214,837,595,27]
    assert (a['pid'],a['ticks'])!=(b['pid'],b['ticks'])
    stat=dict(floats=0,exact_leaves=0,max_error=0.,max_path=None)
    f=a['findings']
    compare(f,b['findings'],stat)
    stat.update(cold_before_main=True,read_main_by_cold=False,
                independent=sha(out/'INDEPENDENT.json'),main=sha(out/'MAIN.json'))
    assert len(f['rows'])==837 and len(f['family'])==12
    assert f['role_fail'].keys()==f['family'].keys()
    steps={}
    def totals(rows):
        known=sum(v[3] is not None for v in rows)
        complete=[v for v in rows if v[4] is not None]
        match=[v[2] for v in rows if v[2] is not None]
        assert all((v[4] is None)==(v[5] is None) and (v[4] is None or v[3] is not None) for v in rows)
        assert all((v[2] is None)==(v[6]>6) for v in rows)
        return dict(n=len(rows),behavior_out=sum(not v[0] for v in rows),
                    query_out=sum(not v[1] for v in rows),same_k_n=len(match),
                    same_k_out=match.count(False) if match else None,
                    known=known,censored=len(rows)-known,full=len(complete),
                    front_uncovered=sum(not v[4] for v in complete),
                    rear_uncovered=sum(not v[5] for v in complete),
                    joint_covered=sum(v[4] and v[5] for v in complete))
    rows=list(f['rows'].values())
    for k,n in [(5,243),(6,243),(7,216),(8,135)]:
        sub=totals([v for v in rows if v[6]==k])
        assert sub['n']==n
        steps[str(k)]=sub
    t=totals(rows)
    assert (t['full'],t['known'],t['censored'],t['behavior_out'],t['query_out'])==(262,595,242,44,0)
    assert t['joint_covered']==sum(v[0] for v in f['family'].values())==253
    assert t['full']==sum(v[1] for v in f['family'].values())
    assert [sum(v[j] for v in f['role_fail'].values()) for j in range(2)]==[t['front_uncovered'],t['rear_uncovered']]
    fam_ok=sum(x==y for x,y in f['family'].values())
    fam_fail=[sum(v[j]>0 for v in f['role_fail'].values()) for j in range(2)]
    rear=f['rear']
    assert rear['full']==6 and rear['full_detected']==1
    assert rear['full']+rear['short']==258 and rear['full_detected']+rear['short_detected']==252
    assert len(f['misses'])==6 and f['links'].keys()==f['misses'].keys()
    cross={ep:dict(k=v[0],hit_step=v[1],full=v[2],k5_ABC=f['links'][ep]) for ep,v in f['misses'].items()}
    link_out=[sum(not e['k5_ABC'][j] for e in cross.values()) for j in range(3)]
    assert all(v['k']==6 and v['full']==(v['hit_step']==300) for v in cross.values())
    starts={ep.rsplit('-B',1)[0] for ep in cross}
    assert starts.issubset(f['wrong'])
    sse=f['sse']
    assert sse['all'][0]==sse['direct'][0]==262 and sse['rear_contact'][0]==6
    assert sse['k5'][0]+sse['k6'][0]==262
    assert abs(sse['k5'][1]+sse['k6'][1]-sse['all'][1])<=1e-9
    base=sqrt(sse['direct'][1]/262)
    rmse=sqrt(sse['all'][1]/262)
    assert abs(base-.3025650536903803)<=1e-9 and abs(rmse-.4245174430493988)<=1e-9
    ideal={}
    for k,val in f['floors'].items():
        assert abs(262*val**2+sse[k][1]-sse['all'][1])<=1e-9
        ideal[k]=dict(n=sse[k][0],sse_mm2=sse[k][1],best_rmse_mm=val,still_worse=val>base)
    risk=dict(complete_n=262,rear_mm=rmse,direct_rear_mm=base,remaining_ideal=ideal,
              excess_sse_mm2=sse['all'][1]-sse['direct'][1],rear=rear,misses=cross,
              miss_starts=len(starts),miss_k5_out_ABC=link_out,
              joint_covered=t['joint_covered'],joint_rate=t['joint_covered']/262,
              row_coverage_95=t['joint_covered']>=ceil(.95*262),family_all_covered=fam_ok,
              family_count=len(f['family']),families_failing_by_role=fam_fail,
              original_comparators=dict(A_speed_reversal='NOT_ESTIMABLE',B_lateral_reversal='NOT_ESTIMABLE',
                                        same_direction='NOT_ESTIMABLE'),risk_gate='NO-GO')
    assert len(f['wrong'])==27 and f['cost'].keys()==f['wrong'].keys()
    assert all(len(x)==36 and set(x)<=set('01') for x in f['wrong'].values())
    wrong=sum(x.count('1') for x in f['wrong'].values())
    assert wrong==88
    target=ceil(.95*972)
    assert target==924 and f['necessary']>0
    changes={}
    for j,tag in enumerate(('M','MA','MC','SC')):
        count=sum(v[j][0] for v in f['cost'].values())
        errors=sum(v[j][1] for v in f['cost'].values())
        assert all(0<=v[j][0]<=9 and 0<=v[j][1]<=f['wrong'][g].count('1') for g,v in f['cost'].items())
        changes[tag]=dict(free_rows=count,min_wrong=errors,upper_correct=972-errors,
                          max_net_gain=wrong-errors,shortfall=max(0,target-972+errors))
    assert changes['M']['free_rows']==len(cross)
    assert changes['MA']['free_rows']==44+len(cross)-link_out[0]
    assert changes['MC']['free_rows']==74+len(cross)-link_out[2]
    for z in f['cost'].values():
        assert len(z)==4 and all(z[i][0]<=z[i+1][0] and z[i][1]>=z[i+1][1] for i in range(3))
    q=dict(n=972,correct=972-wrong,target=target,net_needed=target-972+wrong,
           strict_score_shift_above=f['necessary'],bounds=changes,ranking_pass=False,
           shared_start_n=27,unconstrained_score_bounds_only=True)
    cells=256*512
    box={}
    for tag,(covered,blank,uncertain,digest,lower) in f['area'].items():
        assert covered+blank+uncertain==cells and min(covered,blank,uncertain)>=0
        assert len(digest)==64
        box[tag]=dict(covered=covered,blank=blank,uncertain=uncertain,map_sha256=digest,
                      uncovered_share=[blank/cells,(blank+uncertain)/cells],ideal_extra_disk_lower=lower)
    assert 0<f['tile'][0] and 0<=f['tile'][1]<=176
    support=dict(d_max=.0618029965255788,by_k=steps,overall=t,box=box,
                 k5_tile_slack=f['tile'][0],k5_tiles_meeting_sufficient_condition=f['tile'][1],
                 k5_tile_count=176,query_gate_95=837-t['query_out']>=ceil(.95*837),
                 all_behavior_gate=t['behavior_out']==0,empty_cloud='NOT_ESTIMABLE')
    finish(out,'RESULT','PASS_INDEPENDENT_DIAGNOSTIC_ACTOR_NO_GO',comparison=stat,risk=risk,
           ranking=q,support=support,training_authorized=False,source_partition='EXPOSED_DEVELOPMENT',
           calibration_samples_used=0,return_risk_alignment='UNRESOLVED',both_people_whole_run_50mm='NOT_PASSED',
           independent_layouts='NOT_TESTED',actor_gradient='NOT_TESTED')
if __name__=='__main__':run()
