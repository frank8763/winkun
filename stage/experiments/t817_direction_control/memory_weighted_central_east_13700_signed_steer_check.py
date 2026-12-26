"""Zero-physics checks of the central signed-steer entry and cold reconstruction."""

from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_central_east_13700_signed_steer as entry
import memory_weighted_central_east_13700_signed_steer_audit as cold
import memory_weighted_south_rect8_15300_signed_steer_check as template

CHECKER = Path(__file__).resolve()
TEMPLATE = Path(template.__file__).resolve()
base_replay = template.replay_policy


class CentralClockFixture(template.ClockFixture):
    def save(self, name, arrays):
        # The shared verifier looks for the two fixture failure records by its own names.
        names = {"FAILED_13700.npz": "FAILED_15300.npz", "FAILED_13800.npz": "FAILED_15400.npz"}
        super().save(names.get(name, name), arrays)


def replay_policy(actor, torch, source, role, guard):
    proof = base_replay(actor, torch, source, role, guard)
    episode = source["episode"]
    terminal = dict(episode, states=np.vstack((episode["states"], episode["last_state"])))
    digest = entry.north.archive_hold_digest(terminal, len(episode["states"]) - 1,
                                            episode["final_native_integration"])
    entry.require(digest == source["trace"]["digests"][-1].tobytes().hex(), "archived_terminal_hold_hasher")
    return dict(proof, terminal_hold_hash_reconstructed=digest)


def input_pins(paths, parent, runtime, logic):
    cycle, require = entry.cycle, entry.require
    pins = dict(parent["inputs_sha256"])
    for doc in (entry.STATIC_DOC, *entry.ZERO_DOCS):
        for name, sha in cycle.read(doc / "AUTHORIZATION.json")["inputs_sha256"].items():
            require(pins.setdefault(name, sha) == sha, f"inherited_pin:{name}")
    for name, sha in runtime["runtime_hashes"].items():
        require(pins.setdefault(name, sha) == sha, f"runtime_pin:{name}")
    protocol = Path(logic.L.C.BASE).resolve()
    paths.extend((CHECKER, TEMPLATE, Path(cold.__file__).resolve(), template.lifecycle_audit.__file__,
                  protocol, Path(logic.L.C.read(protocol)["initial"]["path"]).resolve(), entry.pair.volume.ENTRY))
    for module in tuple(sys.modules.values()):
        name = getattr(module, "__file__", None)
        if name:
            path = Path(name).resolve()
            if path.suffix == ".py" and path.is_relative_to(cycle.ROOT) and path.is_file():
                paths.append(path)
    for path in map(Path, paths):
        name = entry.pair.relative(path)
        require(not any(word in name for word in cycle.FORBIDDEN), "permitted_inputs_only")
        sha = cycle.file_sha(path)
        require(pins.setdefault(name, sha) == sha, f"dependency_pin:{name}")
    entry.shared.verify_pins(pins)
    return dict(sorted(pins.items()))


def main():
    fork_failures = template.FORK_FAILURES | {"fork_integral_clock": f"integral_{entry.FORK}"}
    resume_failures = template.RESUME_FAILURES | {"resume_integral_clock": f"integral_{entry.RESUME}"}
    with patch.multiple(template, entry=entry, cold=cold, D=entry.DECISION, H=entry.HOLD,
                        FORK=entry.FORK, RESUME=entry.RESUME, ClockFixture=CentralClockFixture,
                        FORK_FAILURES=fork_failures, RESUME_FAILURES=resume_failures,
                        input_pins=input_pins, replay_policy=replay_policy, __file__=str(CHECKER)):
        if len(sys.argv) == 1:
            template.verify()
        else:
            role, cutoff = sys.argv[1:]
            with patch.object(entry.central.reset, "open_training_session", entry.core.forbid):
                template.check_role(role, float(cutoff))


if __name__ == "__main__":
    main()
