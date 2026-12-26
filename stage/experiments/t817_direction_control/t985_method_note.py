"""Descriptive audit of the fixed T985 intervention pairs. No fitted parameters."""
import numpy as np
import t985_readback as r

def describe(a,score):
    # Each centre contributes one vote per opportunity, not one per physical step.
    out={}
    clock={}
    for side in ('front','rear'):
        group=[v for v in a['analysis']['table'] if v['side']==side]
        assert len(group)==48
        items=[]
        for v in group:
            r.guard()
            c=score['rows'][int(v['key'][1:])]
            assert c['key']==v['key'] and c['arm']=='center' and c['clear']==v['center']
            _,_,g=r.plan.load(r.fixed.ROOT/c['source'])
            z=g[:,20:23].min(axis=1)
            row=dict(key=v['key'],safe=c['clear'],contact=c['contact'],late_k=v['late']['k'] if v['late'] else None)
            for i in (10,5):
                j=np.flatnonzero(z<i/100.)
                f=int(j[0]) if len(j) else None
                row[f'first_below_{i}_frame']=f
                row[f'lead_to_{i}_frames']=None if f is None or not v['late'] else f-100*v['late']['k']
            assert v['early'] and (v['late'] is None or (row['lead_to_5_frames'] is None or row['lead_to_5_frames']>0)==(v['late']['prefix_min']>=.05))
            items.append(row)
        def timing(key):
            vs=[x[key] for x in items if x[key] is not None]
            return dict(n=len(vs),at_or_before=sum(x<=0 for x in vs),within_one_hold=sum(0<x<=100 for x in vs),
                        after_one_hold=sum(x>100 for x in vs),median_s=float(np.median(vs))*.002 if vs else None)
        clock[side]=dict(rows=items,band=timing('lead_to_10_frames'),breach=timing('lead_to_5_frames'))
        for moment in ('early','late'):
            q=a['analysis']['support'][moment][side]
            panel={k:[0,0,0] for k in ('unsafe','safe')}
            ties=dict(both_zero=[],both_one=[],same_inside=[],small_nonzero=[],active=[])
            active_switch=[];effective_flip=[];inactive_flip=[];minima=[]
            for v in group:
                p=v[moment]
                if not p:continue
                k=v['key'];x,y=p['cost'];n=sum(p['clear'])
                panel['safe' if v['center'] else 'unsafe'][n]+=1
                tag=('both_zero' if x==y==0 else 'both_one' if x==y==1 else 'same_inside' if x==y else
                     'small_nonzero' if abs(x-y)<.01 else 'active')
                ties[tag].append(k)
                if n==1 and tag=='active':active_switch.append(k)
                if not v['center'] and n>0:
                    (effective_flip if tag=='active' else inactive_flip).append(k)
                u,w=score['rows'][p['first']:p['first']+2]
                assert [u['clear'],w['clear']]==p['clear'] and [u['cost'],w['cost']]==p['cost']
                assert u['key']==w['key']==k
                minima.append(abs(u['future_min']-w['future_min']))
            unsafe,safe=panel['unsafe'],panel['safe']
            assert sum(unsafe)+sum(safe)==q['observed']==sum(map(len,ties.values()))
            assert unsafe[1]+unsafe[2]==q['rescue'] and safe[0]+safe[1]==q['harm']
            assert unsafe[1]+safe[1]==q['switches']
            out[side+'_'+moment]=dict(center_by_safe_branches=panel,cost_contrasts=ties,active_switch=active_switch,
                rescue_with_active=effective_flip,rescue_without_active=inactive_flip,
                median_abs_future_min_difference_mm=float(np.median(minima))*1000 if minima else None,
                mass_safe=sum(i*(u+v) for i,(u,v) in enumerate(zip(unsafe,safe))),n_branches=q['observed']*2)
    return dict(support=out,clock=clock)

def check_counts(a,score,stats):
    for key,tab in stats['support'].items():
        side,when=key.split('_')
        rows=[v for v in score['rows'] if v['arm'].startswith(when+'_') and
              ('front' if int(v['key'][1:])%4<2 else 'rear')==side]
        assert (len(rows),sum(v['clear'] for v in rows))==(tab['n_branches'],tab['mass_safe'])
        by={v['key']:v for v in score['rows'] if v['arm']=='center'}
        for cat,flag in [('safe',True),('unsafe',False)]:
            vals={v['key'] for v in rows if by[v['key']]['clear']==flag}
            counts=[sum(sum(w['clear'] for w in rows if w['key']==i)==n for i in vals) for n in range(3)]
            assert counts==tab['center_by_safe_branches'][cat]
        metric=stats['clock'][side]
        for x in metric['rows']:
            c=by[x['key']]
            assert x['safe']==c['clear']
            assert (x['first_below_5_frame'] is not None)==(min(c['gap'])<.05)
    return True

def joint_packet():
    import fcntl
    import t987_joint_interface as j
    with (r.R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not r.s.cal.resource()['overlap']
        a,score,p=r.prior()
        r.t.check_receipt(r.REPORT/'LOCAL_READBACK.json')
        conditional=a['analysis']['support']['eligible']
        if conditional:
            r.t.check_receipt(r.R/'t986_memory/LOCAL_READBACK.json')
            r.t.check_receipt(r.R/'t986_report/LOCAL_READBACK.json')
        else:
            assert not (r.R/'t986_memory').exists()
        folder=r.R/('t986_method' if conditional else 't985_method')
        assert not folder.exists()
        stats=describe(a,score)
        assert check_counts(a,score,stats)
        tests=j.synthetic()
        assert tests['head_removal_bit_exact'] and tests['command_gradient_unchanged']
        assert tests['actor_updates']==tests['physical_steps']==tests['optimizer_steps']==0
        folder.mkdir()
        r.write(folder/'SYNTHETIC.json',tests)
        r.write(folder/'DESCRIPTION.json',stats)
        print('Synthetic checks',tests)
        for k,v in stats['support'].items():
            print(k,v['center_by_safe_branches'],[len(x) for x in v['cost_contrasts'].values()],len(v['active_switch']),
                  len(v['rescue_with_active']),len(v['rescue_without_active']),v['median_abs_future_min_difference_mm'],v['mass_safe'],v['n_branches'])
        for k,v in stats['clock'].items():print(k,v['band'],v['breach'])

if __name__=='__main__':
    joint_packet()

