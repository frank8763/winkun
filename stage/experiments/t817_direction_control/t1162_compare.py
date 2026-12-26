"""Third check: substitute both sets of witnesses, including every intermediate step."""
from fractions import Fraction as F
from t1162_control import load,start,finish,sha,isolation

def legal(record,key,isfast):
    r,v=map(F,record[:2])
    tm=None if record[2] is None else F(record[2])
    if key=='B':
        if not F(117,100)<=r<=F(5,4):return False
        c=F(27,100)
        lo,hi=(1520,1710) if isfast else (1760,1950)
    else:
        if not F(473,500)<=r<=F(507,500):return False
        if not isfast:return tm is None and F(41,250)<=v<=F(11,50)
        c=F(21,40)
        lo,hi=(1330,1530) if key=='A_main' else (1792,1807)
    return tm is not None and lo<=1000*tm<=hi and tm*v==r-c

def fits(diff,eps):
    return max(map(abs,diff))==eps*2 and eps>0

def check_pair(line,key,steps):
    first,second=line['pair']
    assert legal(first,key,True) and legal(second,key,False)
    x,u=map(F,first[:2])
    y,v=map(F,second[:2])
    eps=F(line['epsilon'])
    differences=[]
    common=[]
    for n in range(steps[0],steps[-1]+1):
        z=x-F(n,500)*u
        w=y-F(n,500)*v
        mid=(z+w)/2
        assert abs(mid-z)<=eps and abs(mid-w)<=eps
        if n in steps:common.append(str(mid))
        differences.append(z-w)
    end=[differences[0],differences[-1]]
    assert end==list(map(F,line['endpoint_d']))
    assert fits(end,eps) and fits(differences,eps)
    assert not fits(end,eps-F(1,10**8))
    a,b=line['speed_witness']
    assert legal(a,key,True) and legal(b,key,False)
    dv=F(a[1])-F(b[1])
    assert dv>=0 and dv==max(0,F(line['support'][0][0])-F(line['support'][1][1]))
    assert dv*(steps[-1]-steps[0])/2000==F(line['speed_eps'])
    return dict(pair=line['pair'],endpoint_d=line['endpoint_d'],common_observation_m=common,
                max_world_error_m=str(max(map(abs,differences))/2),legal=True,
                all_steps=len(differences),equal_opposite=end[0]==-end[1],shrunken_rejected=True)

def run():
    out=start('RESULT')
    main=load(out/'MAIN.json')
    cold=load(out/'INDEPENDENT.json')
    assert cold['wall_ns']<load(out/'MAIN_START.json')['wall_ns']
    assert cold['read_primary'] is False and main['cuda']['max_error']<=1e-9
    assert cold['convex_hulls']==12
    result={}
    counts=0
    for key in ['A_main','A_edge','B']:
        for j,steps in enumerate([[0,100],[100,200],list(range(0,501,100)),list(range(100,601,100))],1):
            isolation.require_available()
            name=key+'_W'+str(j)
            a,b=main['cells'][name],cold['cells'][name]
            assert a['steps']==b['steps']==steps and b['vectors']==16
            assert b['steps_checked']==a['cuda_check']['steps']==steps[-1]-steps[0]+1
            for field in ('epsilon','ext','support','speed_eps','velocity_coeff','tau','mixed_bound','max_abs'):
                assert a[field]==b[field],(name,field)
            m,i=check_pair(a,key,steps),check_pair(b,key,steps)
            eps=F(a['epsilon'])
            assert eps==max(F(a['last_bound']),F(a['ext'])) and eps<F(a['mixed_bound'])
            assert a['clipped']==(name=='A_main_W4') and m['equal_opposite']==i['equal_opposite']==(not a['clipped'])
            assert (F(a['speed_eps'])==0)==(key=='B')
            if key.startswith('A'):
                other='A_main' if key=='A_edge' else 'A_edge'
                assert all(not legal(w['pair'][0],other,True) for w in (a,b))
            assert not legal(['-1','0',None],key,False)
            if name=='A_main_W4':
                assert eps==F(219,8500) and F(a['ext'])==F(211,8300)
                assert sum(map(F,a['endpoint_d']))/2==F(-11,6375)
            counts+=m['all_steps']+i['all_steps']
            result[name]=dict(steps=steps,primary=m,independent=i,epsilon_m=str(eps),
                epsilon_mm=float(1000*eps),gap_m=str(eps-F(a['ext'])),active=a['active'],
                exact_route_difference_m='0',mixed_bound_m=a['mixed_bound'],speed_only_m=a['speed_eps'],
                gpu_error_m=a['cuda_check']['max_error'],certified=True)
    assert len(main['cells'])==len(cold['cells'])==len(result)==12 and counts==7224
    finish(out,'RESULT','PASS_12_OF_12_REVISED_MATH_ONLY',cells=result,checks=12,
           routes={p:sha(out/(p+'.json')) for p in ['INDEPENDENT','MAIN']},real_rows=0,
           branch_union=False,tolerance=1e-9,exact_max_diff='0',gpu_max_error_m=main['cuda']['max_error'],
           witness_step_checks=counts,old_protocol='INCOMPLETE_PROTOCOL_AUDIT',
           rejection_controls=dict(wrong_fast_branch=16,bad_radius=12,shrunken=24),
           measurement_qualification='NOT_TESTED')
if __name__=='__main__':run()
