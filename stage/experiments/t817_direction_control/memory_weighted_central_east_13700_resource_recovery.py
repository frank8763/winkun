"""One authorized retry of the unconsumed static two-arm block."""

from contextlib import nullcontext
from pathlib import Path
import sys
from unittest.mock import patch

import memory_weighted_central_east_13700_signed_steer as original
import memory_weighted_north_wall_800_first_steer_audit as lifecycle_audit
from memory_weighted_central_east_13700_signed_steer_audit import audit_pair
import supervise_model_validation as resources


cycle, lifecycle = original.cycle, original.lifecycle
ENTRY = Path(__file__).resolve()
DOC = original.DOC.with_name(original.DOC.name + "_resource_recovery")
RUN = original.RUN.with_name(DOC.name)
UNIT = "stage-central-east-13700-signed-steer-resource-recovery.service"
PROTOCOL = original.DOC.parent / "CENTRAL_EAST_13700_STATIC_RESOURCE_RECOVERY.md"


def expected():
    config, root, contexts = original.locked_contract(allow_launch=True)
    old_execution = original.DOC / "EXECUTION.json"
    old_progress = original.RUN / "PROGRESS.json"
    old = cycle.read(old_execution)
    original.require(old["state"] == "INCOMPLETE" and not old["roles"]
                     and old["native_physics_steps"] == old["optimizer_steps"] == 0
                     and old["identities_exited_verified"]
                     and "No continuously isolated" in old["error"], "previous block consumed no science")
    original.require(not list(original.RUN.rglob("ATTEMPT.json")), "previous native attempts")
    sources = (ENTRY, PROTOCOL, old_execution, old_progress,
               original.DOC / "LAUNCH.json", original.DOC / "TRANSPORT_LAUNCH.json")
    return config, root, contexts, {original.pair.relative(p): cycle.file_sha(p) for p in sources}


def registered(allow_launch=False):
    config, root, contexts, pins = expected()
    path = DOC / "AUTHORIZATION.json"
    registration = cycle.read(path)
    original.require(registration == dict(state="AUTHORIZED_RESOURCE_RECOVERY", unit=UNIT,
                                         original_registration_sha256=cycle.file_sha(original.REGISTRATION),
                                         max_native=config["max_native"], max_physics=config["max_physics"],
                                         original_native_attempts=0, original_physics_steps=0,
                                         admission="immediately fail closed on physical core overlap",
                                         locked_recovery_inputs=pins), "recovery authorization")
    config.update(unit=UNIT, smt_isolation_seconds=0)
    config["inputs_sha256"].update(pins)
    config["inputs_sha256"][original.pair.relative(path)] = cycle.file_sha(path)
    return config, root, contexts


def check_now(deadline):
    resources.check_resources()
    return 0.0


def main(mode):
    if mode == "register_and_launch":
        cycle.quiet()
        config, _, _, pins = expected()
        original.require(not DOC.exists() and not RUN.exists(), "unique recovery")
        resources.check_resources()
        DOC.mkdir()
        cycle.write(DOC / "AUTHORIZATION.json", dict(
            state="AUTHORIZED_RESOURCE_RECOVERY", unit=UNIT,
            original_registration_sha256=cycle.file_sha(original.REGISTRATION),
            max_native=config["max_native"], max_physics=config["max_physics"],
            original_native_attempts=0, original_physics_steps=0,
            admission="immediately fail closed on physical core overlap", locked_recovery_inputs=pins))
        mode = "launch"
    with patch.multiple(lifecycle, DOC=DOC, RUN=RUN, ENTRY=ENTRY, UNIT=UNIT,
                        locked_contract=registered, execute=original.execute, findings=original.findings),          patch.object(lifecycle_audit, "audit_pair", audit_pair),          patch.object(resources, "wait_for_clear_cores", check_now),          patch.object(cycle, "pause_on_overlap", lambda *_: nullcontext()):
        lifecycle.main(mode)


if __name__ == "__main__":
    mode, = sys.argv[1:]
    main(mode)
