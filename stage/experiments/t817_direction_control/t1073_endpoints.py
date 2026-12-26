"""A score-order bound, not a threshold search. No operating point is changed."""
from collections import Counter
import fcntl
from t1073_analysis import PAPER, R, guard, read, _sha
from t1071_reader import write


def audit(panel):
    def tag(bits):return ('none','U','A','UA')[int(bits[0])+2*int(bits[1])]
    cases=panel['cases']
    out={}
    for method in ('frozen','direct','paired'):
        bad=[v for v in cases if not v['truth'][0]]
        highest=max(v[method]['lower_mm'] for v in bad)
        kept=[v['i'] for v in cases if v['truth'][0] and v[method]['lower_mm']>highest]
        # Independent comparison using all positive/negative pairs, no thresholds tried.
        assert kept==[v['i'] for v in cases if v['truth'][0] and
                      all(v[method]['lower_mm']>u[method]['lower_mm'] for u in bad)]
        out[method]=dict(highest_negative_mm=highest,max_kept_without_false=len(kept),
                         n_positive=len(cases)-len(bad))
    labels=[tag(c['truth']) for c in cases]
    guesses=[tag(c['paired']['allow']) for c in cases]
    transition=Counter()
    fake=[]
    for i in range(len(cases)):
        if i%4>=2:continue
        transition[labels[i]+' -> '+labels[i+2]]+=1
        if {guesses[i],guesses[i+2]}=={'U','A'} and {labels[i],labels[i+2]}!={'U','A'}:
            fake.append(i)
    assert fake==panel['methods']['paired']['contrasts']['rear']['fake']
    wrong=[v for v in cases if v['truth'][0]!=v['paired']['allow'][0]]
    out.update(transitions=dict(transition),false_swaps=fake,
               wrong_u=[v['i'] for v in wrong],wrong_front_limited=sum(v['paired']['limiting']==2 for v in wrong),
               wrong_zero_front_margin=sum(v['paired']['front_buffer_mm']==0. for v in wrong))
    return out


if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        guard()
        f=PAPER/'NUMERICAL_CHECK.json'
        result=read(f)
        out={k:audit(result[k]) for k in ('retrospective','independent')}
        out['source_sha256']=_sha(f)
        write(PAPER/'ENDPOINTS.json',out)
        assert read(PAPER/'ENDPOINTS.json')==out
        print(out)

