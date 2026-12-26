"""Complete the missing English note and receipt only. Preserve the first report files."""
from t1055_report import *
from t1055_report import _sha,_retired
def finish():
    proof,a,c=audit();guard()
    source=Path(__file__).resolve().with_name('t1055_report.py')
    pic=D/'T1055_UNCERTAINTY.png';doc=D/'T1055_UNCERTAINTY_RESULTS.md';note=D/'T1055_PAPER_NOTE.md'
    assert not note.exists() and PAPER.is_dir() and not list(PAPER.iterdir())
    assert _sha(source)=='490aa91de425461e570ee89452033d95980ece67fe2a8514fc5b79f2db126ee0'
    assert _sha(doc)=='91fc912be7b155ec8efb368603ba89565a465d18f09cfee25c09f01d87b956e1'
    assert _sha(pic)=='b11c2dcf598f32f98e700a7e9949fec4e04c787b592b0460d25a0a5b87224352'
    seal=q.fitdev.DEST/'LOCAL_READBACK.json'
    t.check_receipt(seal)
    assert _sha(seal)=='f39d859cc9870572a74741c12ef435b09459ee08932f84c2b08eaf0cfa9311ef'
    pred=read(OUT/'FORECAST.json');rows=read(OUT/'read/RESULT.json')
    ad=a['adaptive'];perm=ad['permission'];rp=ad['pairs'];r=a['pairs']['rear'];b=r['base'];u=r['update']
    diag=contrast(rows,pred,a);speed=speed_audit(a)
    def measured(i,j):return min(rows[i]['arms'][3-j]['gap'])*1000
    def en(k):
        return ' and '.join(f'{arm} retained {len(v["keep"])}/{v["safe"]} safe actions with {len(v["unsafe"])} false permissions' for arm,v in zip('UA',perm[k]['all']))
    article=f"""# Uncertainty scaling and rear-pedestrian speed reversals

## Design

We tested a frozen clearance predictor on eight new stress layouts. Each layout generated eight starts by crossing two mirror sides, two front-pedestrian speeds and an actual decrease or increase in rear-pedestrian speed. The rear paths shared an observed prefix through 1.0 s. Each matched action pair shared its history through 3.6 s. U applied no further drive offset after the early increase. A applied a negative drive offset from 3.6 to 6.0 s. Success required arrival and at least 50 mm of clearance from all three pedestrians throughout the rollout. Permission was evaluated offline.

The empirical uncertainty scale was the root mean square of five residuals from distinct nearest development layouts, with a 1 mm floor. Neighbors were selected in a six-dimensional prediction space using 24 reference layouts. On 16 separate calibration layouts, each arm received a fixed allowance and a multiplier for the local scale, both calibrated against the same false permissions. Only one U error and four A errors supported calibration. Removing the layout with the only U error made its allowance undefined.

## Held-out observations

Without an allowance, {en('raw')}. With the legacy {mm(1000*pred['q'])} mm allowance, {en('legacy')}. With the matched fixed allowance, {en('matched')}. With adaptive scaling, {en('adaptive')}. The adaptive minus matched retention differences had descriptive 95% intervals of {ci(ad['interval_pp']['matched'][0])} and {ci(ad['interval_pp']['matched'][1])} percentage points for U and A. We resampled intact layouts within three prespecified distance strata 10,000 times. The joint retention and false-permission criterion {'passed' if c['q1'] else 'failed'}.

The signed action contrast was the minimum clearance under A minus that under U. Updating the rear speed estimate changed the RMSE of the within-pair contrast change from {mm(b['rmse'])} to {mm(u['rmse'])} mm over {r['n']} valid pairs. The descriptive interval for the reduction was {ci(a['bootstrap'])} mm. Both endpoints were classified correctly in {pairrate(rp['reverse'],'base')} versus {pairrate(rp['reverse'],'update')} reversal pairs and {pairrate(rp['same'],'base')} versus {pairrate(rp['same'],'update')} same-direction pairs. Reversals occurred in {len(rp['reverse']['layouts'])} layouts. In {len(rp['material']['slow'])} pairs both reversed contrasts exceeded 1 mm in magnitude. In {len(rp['exclusive']['slow'])} pairs the uniquely safe action changed. An empty category provides no evidence of accuracy. The prespecified reversal criterion {'passed' if c['q2'] else 'failed'}.

All five reversals arose in the farthest lateral-distance stratum. Both actions were safe at all ten endpoints. Four of four positive-side pairs and zero of one negative-side pairs were identified. The only start with U as the uniquely safe arm was L47. U achieved {mm(measured(47,0))} mm and A achieved {mm(measured(47,1))} mm. Although the predicted contrast favored U, the adaptive rule rejected U and permitted A. At L43 neither arm qualified, yet A was permitted. Both false permissions were clearance violations without contact.

The action contrast used the original, unclipped clearance predictions. Margins affected permission only. Layouts were deliberately selected by geometry ranges to stress the predictor. The finite panel cannot establish population-level safety or the prevalence of reversals. No policy parameters were updated and the readout never selected an action during the rollouts.

[Protocol](T1054_FACTOR_PROTOCOL.md) · [Results by arm and case](T1055_UNCERTAINTY_RESULTS.md) · [Figure](T1055_UNCERTAINTY.png)
"""
    failure=PAPER/'REPORT_FAILURE.json'
    write(failure,dict(script=_sha(source),line=294,exception='AssertionError: T1055_PAPER_NOTE.md',
      issue='The Chinese report linked to the English note before the note was written.',
      original_cn=_sha(doc),original_png=_sha(pic),physics=0,forecast=0,training=0))
    with note.open('x') as f:f.write(article)
    assert note.read_text()==article
    for file in [doc,note]:
        for link in re.findall(r'\]\(([^)]+)\)',file.read_text()):assert (D/link).is_file(),link
    write(PAPER/'EXIT_AND_HASH.json',dict(proofs=proof,calibration=_sha(seal),pid=os.getpid(),ticks=workers.fixed.base.service.startticks(os.getpid()),remote=False,rank_check=diag,measured_speed=speed))
    fs=[source,failure,Path(__file__).resolve(),PAPER/'EXIT_AND_HASH.json',doc,note,pic,seal,H/'LOCAL_READBACK.json',OUT/'LOCAL_READBACK.json']
    assert sum(p.stat().st_size for p in fs)+proof[1]['bytes']<63*2**20
    t.receipt(fs,PAPER/'LOCAL_READBACK.json');print('SHA',_sha(PAPER/'LOCAL_READBACK.json'))
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        finish()
