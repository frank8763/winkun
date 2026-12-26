"""Run once-only frozen endpoints on the audited central short reset."""

from pathlib import Path
import sys
from unittest.mock import patch

import memory_weighted_central_short_nnw_box_wall_post_zero as zero
import memory_weighted_north_shallow_three_posts_endpoints as paired


cycle, core = paired.cycle, paired.core
DOC = cycle.DOC / "central_short_nnw_box_wall_post_endpoints"
RUN = cycle.RUN / DOC.name
ENTRY = Path(__file__).resolve()
ROLES = paired.ROLES


def register():
    cycle.quiet()
    assert not RUN.exists() and not (DOC / "AUTHORIZATION.json").exists()
    root_file = zero.ROOT_FILE
    root = cycle.read(root_file)
    inputs = set()
    for block, path, gate, qualification in (
        (zero.static, zero.static.ROOT, "static_qualified", "STATIC_PASS_PENDING_ZERO_STEP"),
        (zero, root_file, "qualified", "ZERO_STEP_PASS"),
    ):
        assert not (block.DOC / "CLOSED_ROOT.json").exists()
        status = cycle.verified_close(block.DOC)
        assert status["state"] == "INDEPENDENT_AUDIT_PASS" and status["main_and_cold_byte_identical"]
        assert status["qualification_state"] == qualification and path.read_bytes() == root_file.read_bytes()
        results = [block.RUN / f"{role}_result.json" for role in ROLES]
        assert results[0].read_bytes() == results[1].read_bytes()
        report = cycle.read(results[0])
        assert report[gate] and report["root"] == root["id"] and report["native_physics_steps"] == 0
        assets = [path, *results, block.DOC / "AUTHORIZATION.json", block.DOC / "EXECUTION.json"]
        inputs.update((*assets, *cycle.verified_index(block.DOC, assets)))

    packets = {role: zero.RUN / f"{role}_factory" / "ZERO_STEP.json" for role in ROLES}
    inputs.update((*packets.values(), *cycle.verified_index(zero.DOC, packets.values())))
    assert packets["main"].read_bytes() == packets["audit"].read_bytes()
    snapshot = cycle.read(packets["main"])
    assert [len(snapshot[key]) for key in ("integral", "packet", "execution_history")] == [203, 120, 3]
    assert all(len(history) == 4 for history in snapshot["execution_history"])
    assert root["split"] == "training_only" and root["cap"] == 34697 and root["fork_decision"] == 0
    assert root["physics_step_s"] == .002 and root["hold_physics_steps"] == 100
    assert root["id"] == zero.static.nomination.ROOT_ID and root["seed"] == zero.static.nomination.SEED
    models = [root["frozen_model_provenance"][name] for name in paired.POLICIES]
    assert cycle.ROOT / models[1]["path"] == core.ADAPTED
    for model in models:
        path = cycle.ROOT / model["path"]
        assert cycle.file_sha(path) == model["file_sha256"]
        inputs.add(path)
    zero_pins = cycle.read(zero.DOC / "AUTHORIZATION.json")["inputs_sha256"]
    height = root["archive_geometry_paths"]["height_domain"]
    for name in {path for path in zero_pins if path.endswith((".py", ".xml"))} | set(height.values()):
        assert not any(token in name for token in cycle.FORBIDDEN)
        path = cycle.ROOT / name
        assert cycle.file_sha(path) == zero_pins[name]
        inputs.add(path)
    config = dict(root_file=str(root_file.relative_to(cycle.ROOT)), height_domain=height,
                  policies=[model["policy_sha256"] for model in models],
                  zero_step={role: str((zero.RUN / f"{role}_result.json").relative_to(cycle.ROOT)) for role in ROLES},
                  snapshots={role: str(path.relative_to(cycle.ROOT)) for role, path in packets.items()})
    cycle.register(DOC, RUN, ENTRY, "stage-central-short-nnw-box-wall-post-endpoints", config, inputs, endpoints=True)


def solve(auth, role):
    with patch.object(zero.east.construction, "open_training_session", zero.east.open_training_session):
        result = paired.solve(auth, role)
    result["state"] = "STAGE_CENTRAL_SHORT_ENDPOINTS_AUDITED"
    return result


def findings(result, status):
    return paired.findings(result, status).replace(
        "# 北侧浅斜三柱固定双端点", "# 中央 112.5° 短西北向固定双端点", 1)


if __name__ == "__main__":
    mode, = sys.argv[1:]
    with patch.object(cycle, "READBACK", zero.static.VOLUME), patch.multiple(paired, DOC=DOC, RUN=RUN, zero=zero.east):
        # The paired runner reads the zero-step root through this module.
        with patch.object(paired.zero, "ROOT_FILE", zero.ROOT_FILE):
            if mode == "register":
                register()
            elif mode == "close":
                cycle.close(DOC, RUN, ENTRY, findings)
            elif mode == "recover_backup":
                cycle.archive(DOC, RUN, ENTRY, recovery=True)
            else:
                pair = paired.endpoints.pair
                with patch.multiple(pair, DOC=DOC, RUN=RUN):
                    cycle.run_worker(DOC, RUN, ENTRY, mode, solve, supervise=pair.supervise)
