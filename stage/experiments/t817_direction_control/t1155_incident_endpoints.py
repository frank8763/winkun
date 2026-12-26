"""Post-incident accounting by endpoint. No import of experiment code."""
import json
from pathlib import Path
def count(root):
    ep=json.loads((root/'t1150_contact/EPISODES.json').read_bytes())
    total=frames=m=windows=events=0
    for z in ep.values():
        n=z['n'];total+=n;frames+=(n+99)//100
        for start in range(500,n,100):
            windows+=1
            event=(z['end']!='timeout' and n<=start+300)
            events+=int(event)
            m+=min(300,n-start)-int(event)
    return dict(windows=windows,events=events,valid=m,frames=frames,ticks=total,
        decoded_ticks_three_runs=3*total,decoded_frames_three_runs=3*frames,
        cpu_min_per_run=m*2,gpu_per_run=32*2,total_min_two_runs=2*(m*2+64))
