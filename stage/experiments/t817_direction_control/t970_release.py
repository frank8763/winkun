"""Descriptive timing after the registered run. No selection of alternative horizons."""
from t970_report import R,D,out,read,write,cal,fcntl
from collections import Counter
from statistics import median

def timing():
    s=read(out/'CHECK.json');r=s['rows']
    table=Counter((x['layout'],x['during'],x['category']) for x in r)
    delays={}
    for x in r:
        if x['during']=='both' and x['category']=='drive' and x['layout']=='flank':
            assert None not in x['first_bad_s'][:2]
            ms=round(max(x['first_bad_s'][:2])*1000)-2200
            assert ms>0
            delays[x['key']]=ms
    return dict(post_hoc=True,changes=[list(k)+[v] for k,v in sorted(table.items())],
      first_violation_of_last_brake_ms=delays,range_ms=[min(delays.values()),median(delays.values()),max(delays.values())],
      within_first_cycle=sum(v<=200 for v in delays.values()),
      still_at_fork_rescue=sum(bool(x['rescue']) and x['parked'] for x in r),
      near_0_1mm=sum(abs(v-.05)<=.000100001 for x in r for v in x['min_m']))
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);cal.resource()
        a=timing();write(out/'RELEASE.json',a);print(a)
