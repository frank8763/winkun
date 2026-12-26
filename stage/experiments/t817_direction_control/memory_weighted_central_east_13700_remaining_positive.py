"""Execute only the still-unattempted positive arm in its own output directory."""

from contextlib import nullcontext
from pathlib import Path
import sys
from unittest.mock import patch

import memory_weighted_central_east_13700_resource_recovery as previous

original, cycle, lifecycle = previous.original, previous.cycle, previous.lifecycle
resources, lifecycle_audit = previous.resources, previous.lifecycle_audit
ENTRY = Path(__file__).resolve()
DOC = original.DOC.with_name(original.DOC.name + "_remaining_positive")
RUN = original.RUN.with_name(DOC.name)
UNIT = "stage-central-east-13700-signed-steer-remaining-positive.service"
PROTOCOL = original.DOC.parent / "CENTRAL_EAST_13700_STATIC_REMAINING_POSITIVE.md"
PARTIAL = previous.DOC / "PARTIAL_EVIDENCE.json"


def inputs():
    config, root, contexts = previous.registered()
    partial = cycle.read(PARTIAL)
    assert partial["attempted_arms"] == ["negative"] and partial["unattempted_arms"] == ["positive"]
    assert not list(previous.RUN.glob("arm_2"))
    files = {ENTRY, PROTOCOL, PARTIAL, previous.RUN / "PROGRESS.json", previous.DOC / "LAUNCH.json"}
    for name, (size, sha) in partial["members"].items():
        path = previous.RUN / "arm_1" / name
        assert path.stat().st_size == size and cycle.file_sha(path) == sha
        files.add(path)
    assert partial["physical_steps_upper"] + original.CAP <= config["max_physics"] == 69_394
    pins = {original.pair.relative(p): cycle.file_sha(p) for p in files}
    auth = dict(state="AUTHORIZED_REMAINING_POSITIVE", unit=UNIT, max_native=1,
                max_physics=original.CAP, historical_negative_physics_upper=partial["physical_steps_upper"],
                inputs=pins)
    return config, root, contexts, auth


def locked_contract(allow_launch=False):
    config, root, contexts, auth = inputs()
    path = DOC / "AUTHORIZATION.json"
    assert cycle.read(path) == auth
    config.update(unit=UNIT, max_native=1, max_physics=original.CAP)
    config["inputs_sha256"].update(auth["inputs"])
    config["inputs_sha256"][original.pair.relative(path)] = cycle.file_sha(path)
    return config, root, contexts


def execute(auth, root, contexts, *args):
    positive, = (c for c in contexts if c["kind"] == "positive")
    with patch.object(original, "RUN", RUN):
        original.execute(auth, root, [positive], *args)


def audit(auth, root, contexts, *args):
    with patch.object(original, "RUN", RUN):
        result = previous.audit_pair(auth, root, contexts, *args)
    negative, positive = result["arms"]
    assert negative["kind"] == "negative" and not negative["attempted"] and positive["kind"] == "positive"
    return result


def findings(result, status):
    text = original.findings(result, status)
    return text + "\n原负向删失原件和步账在独立恢复块保留。此目录仅尝试原剩余正向臂。\n"


def main(mode):
    if mode == "register_and_launch":
        cycle.quiet()
        assert not DOC.exists() and not RUN.exists()
        _, _, contexts, auth = inputs()
        def confirm(_auth, _root, selected):
            assert original.RUN == RUN and [row["kind"] for row in selected] == ["positive"]
        with patch.object(original, "execute", confirm):
            execute(None, None, contexts)
        resources.check_resources()
        DOC.mkdir()
        cycle.write(DOC / "AUTHORIZATION.json", auth)
        mode = "launch"
    with patch.multiple(lifecycle, DOC=DOC, RUN=RUN, ENTRY=ENTRY, UNIT=UNIT,
                        locked_contract=locked_contract, execute=execute, findings=findings),          patch.object(lifecycle_audit, "audit_pair", audit),          patch.object(resources, "wait_for_clear_cores", previous.check_now),          patch.object(cycle, "pause_on_overlap", lambda *_: nullcontext()):
        lifecycle.main(mode)


if __name__ == "__main__":
    mode, = sys.argv[1:]
    main(mode)
