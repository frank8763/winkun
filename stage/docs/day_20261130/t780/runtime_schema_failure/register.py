"""Register one zero-physics main, independent audit and bounded backup."""
from pathlib import Path
import time
import t780_common as C

PREPARATION_START = 1796033009


def main():
    assert time.time() < PREPARATION_START+240
    assert not C.OUT.exists()
    previous = C.read(C.DOC.parent/'t779/POST_FINALIZER_CHECK.json')
    prior = [row['Id'] for row in previous['actual_units']]+['stage-t780-main.service']
    C.exited(prior)
    C.resources()
    units = {mode: f'stage-t780-{mode}2.service' for mode in C.CAPS}
    C.exited(list(units.values()))
    expected = {name: row['sha256'] for name, row in C.read(C.DOC.parent/'t779/INPUT_MANIFEST.json').items()}
    for number, want in [(17,'e28822469e5f9a296b93c8c3e9fd76ac70c4315629a18bbe7e56fea413e44553'),
                         (5,'2b4011c950a9d3a27a292be2786e5ca7b82ed0bc343931582a9d99a6604f5e1f')]:
        expected[str(C.ROOT/f'stage/runs/t769_overlap_support_native/record_{number:03d}_candidate.npz')] = want
    for file in [*C.HERE.glob('*.py'), C.DOC/'PRIMARY_REVIEW.md',
                 *[C.DOC.parent/'t779'/name for name in ('QUERY_DEPENDENT_RETENTION_PROPOSAL.md',
                 'QUERY_DEPENDENT_ZERO_PHYSICS_PREFLIGHT.md','AUTHORIZATION.json','RESULTS.json')],
                 *[C.ROOT/f'stage/runs/t779_aprime_feedback/attempt_{i:02d}.npz' for i in (0,2,3)]]:
        expected.setdefault(str(file), None)
    manifest = {}
    for name, want in sorted(expected.items()):
        file = Path(name)
        st, got = file.stat(), C.sha(file)
        assert want is None or want == got, name
        manifest[name] = dict(sha256=got, stat=[st.st_size, st.st_mtime_ns])
    runs = C.used(C.ROOT/'stage/runs')
    admission = 10683731148+34*2**20
    assert runs+2**20+128*2**20 < admission
    auth = dict(id='T780_QUERY_DEPENDENT_ZERO_PHYSICS',
        user_source='继续；按已定650秒零物理预检，11次原生另定。',
        preparation_start=PREPARATION_START, preparation_stop=PREPARATION_START+240,
        units=units, prior_units=prior,
        phase_latest_stop=dict(main=PREPARATION_START+370, audit=PREPARATION_START+500,
                               sync=PREPARATION_START+650),
        absolute_all_stop=PREPARATION_START+650,
        own_bytes=2**20, global_hard_bytes=10*2**30, admission_bytes=admission,
        runs_at_start=runs, science_reserve_s=430, audit_reserve_s=130, transport_reserve_s=90,
        science_total=105830, audit_total=32615,
        physics_total=53709594, commands_total=2163, new_physics=0, new_native_commands=0,
        new_backward=0, new_optimizer=0, new_closed_form_per_role=1,
        independent_closed_form_recomputations=1, no_successor=True,
        locked_queries=[17,5], max_asset_bytes_each_direction=3*2**20)
    C.save(C.DOC/'AUTHORIZATION.json',auth)
    C.save(C.DOC/'INPUT_MANIFEST.json',manifest)
    C.save(C.DOC/'REGISTERED.json',dict(authorization_sha256=C.sha(C.DOC/'AUTHORIZATION.json'),
        input_manifest_sha256=C.sha(C.DOC/'INPUT_MANIFEST.json'), input_count=len(manifest),
        units=units, prior_units_PID0=len(prior)))
    print('T780 locked', len(manifest), 'inputs and', len(prior), 'exited units', flush=True)


if __name__ == '__main__':
    main()
