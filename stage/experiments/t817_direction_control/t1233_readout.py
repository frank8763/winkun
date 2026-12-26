"""Read only the completed physical sample. Resume just the pending DEV predictions and scores."""
from t1178_control import *
import t1233_control as c
base=c.O
out=c.O=base/'CONTINUE'
c.CODE=E/'t1233_readout_worker.py'
def finish_dev():
    expected=192;stage='DEV';root=out/stage
    seen={tuple(load(f)[2]) for f in (out/'CAL/input').glob('*.json')}
    assert len(seen)==84
    run=c.run
    pinfiles=c.pinfiles
    from t1202_control import same
    regsha=c.regsha
    files=sorted((root/'input').glob('*.json'));assert len(files)==expected
    stamps=[tuple(load(f)[2]) for f in files]
    assert len(set(stamps))==expected and not seen.intersection(stamps)
    seen.update(stamps)
    raw=pinfiles([*files,*root.glob('COLLECT_*/*/ticks.jsonl.gz'),*root.glob('COLLECT_*/*/decisions.jsonl')])
    assert len(raw)==3*expected
    put(root/'CAPTURE_HASHES.json',raw)
    run(stage,'COLD');cold=sha(root/'COLD.json')
    run(stage,'GPU');assert cold==sha(root/'COLD.json')
    cpu,gpu=[load(root/(mode+'.json')) for mode in ('COLD','GPU')]
    stats=same(cpu,gpu);missing=[k for k,v in cpu.items() if v[0] is None]
    pp=pinfiles([root/(s+'.json') for s in ['COLD','GPU','CAPTURE_HASHES']])
    pp.update(raw);verify(pp)
    put(root/'PREDICTION_SEAL.json',dict(time_ns=time.time_ns(),pins=pp,registration=regsha,
        comparisons=stats,unregistered_tracks=missing,rows=expected,decoded_labels=False))
    assert not missing,missing
    c.sealsha=sha(root/'PREDICTION_SEAL.json')
    run(stage,'AUDIT');a=sha(root/'AUDIT.json')
    run(stage,'MAIN');assert a==sha(root/'AUDIT.json')
    audit=load(root/'AUDIT.json');main=load(root/'MAIN.json')
    match=same(audit,main)
    steps=sum(f.stat().st_size for f in root.glob('COLLECT_*/steps.u8'))
    assert steps==audit['steps']<=expected*900 and len(main['truth'])==expected
    verify(pp)
    put(root/'COMPARE.json',dict(predictions=stats,score=match,audit=a,main=sha(root/'MAIN.json'),seal=c.sealsha,steps=steps))
    return audit

with locked():
    a=health()
    assert sha(out/'FAILED.json')=='f92b3bdfde1b2da0bf10485102d4298a05c1d5f18c3cc50e430f8cf3290f740b'
    assert sha(out/'OWNER.json')=='a70228db1be11fdb5867841361ded6f236ec33b44081b2970342c28d0be4cce4'
    c.qsha=sha(out/'Q95.json')
    assert c.qsha=='d6718048255bfc7a3e5b492da075a30791c12b74c3a5ffcf22e18044e67c8f74'
    old=load(out/'OWNER.json')
    c.until=old['until'];c.src=old['pins'];c.regsha=old['registration']
    verify(c.src)
    assert c.CODE.read_text()==(E/'t1233_resume_worker.py').read_text().replace("load(O/'OWNER.json')","load(O/'READOUT_OWNER.json')")
    root=out/'DEV'
    assert not (out/'RESULT.json').exists() and not (root/'CAPTURE_HASHES.json').exists() and not list(root.glob('COLD*'))
    assert not (base/'STOP').exists() and not (out/'STOP').exists()
    cards=load(base/'REGISTRATION.json')['cards']['DEV']
    retired=[(old['pid'],old['ticks'])]
    for pid,start,cpu in load(root/'COLLECT_START.json')['workers']:
        retired.append((pid,start))
        z=load(root/f'COLLECT_{cpu}_ID.json')
        assert [z['pid'],z['ticks'],z['cpu']]==[pid,start,[cpu]]
        sub=root/f'COLLECT_{cpu}'
        assert sorted(f.name for f in sub.glob('T1233-*'))==sorted(cards)[c.CPUS.index(cpu)::7]
        assert 'Traceback' not in (root/f'COLLECT_{cpu}.log').read_text()
        assert set((sub/'steps.u8').read_bytes())=={49}
    retire(retired)
    assert {f.stem for f in (root/'input').glob('*.json')}==set(cards)
    for k in cards:
        sub,=root.glob('COLLECT_*/'+k)
        assert (sub/'ticks.jsonl.gz').stat().st_size>0
        with (sub/'decisions.jsonl').open() as stream:
            pre=[json.loads(next(stream)) for j in range(6)]
        assert load(root/'input'/(k+'.json'))==[[q['frame']['packet'] for q in pre],pre[-1]['command']['a'],[pre[-1]['observation_hash'],pre[-1]['action_hash']]]
    c.src.update(c.pinfiles([*out.rglob('*'),E/'t1233_score_continue.py',E/'t1233_score_worker.py',D/'T1233_PIN_BINDING.md',c.CODE,Path(__file__).resolve(),D/'T1233_SCORE_CONTINUATION.md']))
    assert time.monotonic()<c.until
    put(out/'READOUT_OWNER.json',dict(**who(),until=c.until,pins=c.src,admission=a,retired=retired,registration=c.regsha))
    try:
        dev=finish_dev()
        steps=load(out/'CAL/COMPARE.json')['steps']+dev['steps']
        assert steps==load(out/'FAILED.json')['steps_written']
        for cpu in c.CPUS:
            sub=root/f'COLLECT_{cpu}'
            assert sum(dev['truth'][k.name][4] for k in sub.glob('T1233-*'))==(sub/'steps.u8').stat().st_size
        put(out/'RESULT.json',dict(**c.summarize(dev),steps=steps,q=load(out/'Q95.json')['q'],
            dev_comparison=sha(root/'COMPARE.json'),actor_updates=0,critic_updates=0,optimizer_steps=0,
            original_process_exit_codes='UNCONFIRMED_AFTER_YIELD',physical_repeats=0))
        put(out/'CLOSEOUT.json',dict(registration=c.regsha,end=c.check(),seconds=time.monotonic()-c.until+1200,**who()))
    except BaseException:
        put(out/'READOUT_FAILED.json',dict(error=traceback.format_exc(),**who()))
        raise
