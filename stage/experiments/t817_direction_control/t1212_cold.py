from collections import Counter,defaultdict
import json, math

def check_shape(x,k,end,status):
 start=k*100; h3=x['horizons'][2]; r=x['r1']; hs=x['horizons']; n=min(end-start,300); hit=end<=start+300 and status=='collision'; full=n==300 and not(status=='missing' and end<=start+300); y=1 if hit else 0 if full else None
 assert (x['k'],x['step'])==(k,start) and abs(x['time']-start*.002)<1e-9
 assert (h3['h'],h3['n'],h3['full'],h3['y'],h3['hit_step'],h3['censored'])==(300,n,full,y,n if hit else None,status if y is None else None)
 assert h3['hazard']==(y if n>200 else None) and h3['prior_below']==hs[0]['prior_below']
 assert h3['warning']==(k==5 and h3['cause']=='rear' and not any(h3['prior_below']) and 100<=n<=300)
 assert r['terminal_status']==(status if n<300 and status!='running' else 'window_complete') or (status=='collision' and r['terminal_status']=='collision')
 assert r['observed_steps']==n and r['window_complete']==full and r['eligible_brier']==full and r['eligible_regression']==full and r['y_collision']==y
 assert r['censoring_reason']==(h3['censored'] or 'none') and r['clearance_scope']==('complete_window' if full else 'observed_prefix_only')
 return [n,full,h3['cause'] or ('none' if full else 'censored'),h3['hit_step'] or 0,*[t or 0 for t in h3['first_below_steps']]]

def cells(entries):
 g=defaultdict(list)
 for key,c,t in entries:g[key].append((c,t))
 values=list(g.values());out={'classes':len(values),'duplicate_classes':sum(len(x)>1 for x in values),'max_class':max((len(x) for x in values),default=0)}
 rows=[]
 for fun in (lambda c,t:c,lambda c,t:c=='rear',lambda c,t:(c,t)):
  mins=[]
  for z in values:
   q=Counter(fun(c,t) for c,t in z if c!='censored');mins.append(sum(q.values())-max(q.values(),default=0))
  rows.extend([sum(i>0 for i in mins),sum(mins)])
 out['conflict_classes_role'],out['empirical_min_errors_role'],out['conflict_classes_rear'],out['empirical_min_errors_rear'],out['conflict_classes_role_step'],out['empirical_min_errors_role_step']=rows;return out

def run(entries):return cells(entries)
