"""Verify the locked central short layout in one native zero-step block."""

from pathlib import Path
import sys
from unittest.mock import patch

import memory_weighted_central_short_nnw_box_wall_post_static as static
import memory_weighted_short_eastbound_tandem_post_box_zero as east


cycle = static.cycle
DOC = cycle.DOC / "central_short_nnw_box_wall_post_zero_step"
RUN = cycle.RUN / DOC.name
ROOT_FILE = DOC / "ROOT.json"
ENTRY = Path(__file__).resolve()
ROLES = east.ROLES


def register():
    cycle.quiet()
    assert not RUN.exists() and not (DOC / "AUTHORIZATION.json").exists()
    approved = cycle.verified_close(static.DOC)
    assert approved["qualification_state"] == "STATIC_PASS_PENDING_ZERO_STEP"
    assert approved["state"] == "INDEPENDENT_AUDIT_PASS" and approved["main_and_cold_byte_identical"]
    paths = {role: static.RUN / f"{role}_result.json" for role in ROLES}
    static_auth = static.DOC / "AUTHORIZATION.json"
    assets = {static.ROOT, static_auth, static.DOC / "EXECUTION.json", *paths.values()}
    inputs = assets | set(cycle.verified_index(static.DOC, assets))
    assert paths["main"].read_bytes() == paths["audit"].read_bytes()
    root = cycle.read(static.ROOT)
    assert cycle.file_sha(static.ROOT) == cycle.read(static_auth)["root_sha256"]
    assert static.ROOT.read_bytes() == static.nomination.ROOT_FILE.read_bytes()
    assert root["id"] == static.nomination.ROOT_ID and root["split"] == "training_only"
    report = cycle.read(paths["main"])
    assert report["root"] == root["id"] and report["static_qualified"] and report["equal_to_locked_nomination"]
    assert len(report["gates"]) == 9 and all(report["gates"].values())
    packet = report["packets"][0]
    assert packet["progress_m"] == 0 and [beam["index"] for beam in packet["first_returns"]] == list(range(48))
    assert len(root["obstacles"]) == 5 and len(report["obstacle_layout"]) == 21

    prior = cycle.verified_close(east.DOC)
    assert prior["qualification_state"] == "ZERO_STEP_PASS" and prior["main_and_cold_byte_identical"]
    prior_auth = east.DOC / "AUTHORIZATION.json"
    prior_result = east.RUN / "main_result.json"
    inputs.update((prior_auth, prior_result, *cycle.verified_index(east.DOC, (prior_auth, prior_result))))
    known = cycle.read(prior_auth)
    reset = cycle.read(prior_result)["reset"]
    scenes = {*known["known_scenes"], reset["scene_sha256"], root["baseline_scene_sha256"]}
    integrals = {*known["known_integrals"], reset["integration_sha256"]}
    pins = {name: digest for name, digest in known["inputs_sha256"].items() if name.endswith((".py", ".xml"))}
    for name, digest in (pins | root["inputs_sha256"]).items():
        assert not any(token in name for token in cycle.FORBIDDEN), name
        path = cycle.ROOT / name
        assert cycle.file_sha(path) == digest, name
        inputs.add(path)

    if not ROOT_FILE.exists():
        with ROOT_FILE.open("xb") as file:
            file.write(static.ROOT.read_bytes())
    assert ROOT_FILE.read_bytes() == static.ROOT.read_bytes()
    config = dict(root_sha256=cycle.file_sha(ROOT_FILE), root_file=str(ROOT_FILE.relative_to(cycle.ROOT)),
                  evaluation_ids=root["role_manifest"], known_scenes=sorted(scenes), known_integrals=sorted(integrals),
                  static={role: str(path.relative_to(cycle.ROOT)) for role, path in paths.items()})
    cycle.register(DOC, RUN, ENTRY, "stage-central-short-nnw-box-wall-post-zero", config, inputs | {ROOT_FILE}, zero=True)


def solve(auth, role):
    assert cycle.file_sha(ROOT_FILE) == auth["root_sha256"]
    with patch.multiple(east, DOC=DOC, RUN=RUN, ROOT_FILE=ROOT_FILE):
        result = east.solve(auth, role)
    probes = result["contacts"]["named_probes"]
    assert set(probes) == set(cycle.read(ROOT_FILE)["obstacles"])
    return dict(result, state="STAGE_CENTRAL_SHORT_ZERO_AUDITED", scratch_probes=len(probes))


def findings(result, status):
    title = "# 中央 112.5° 短西北向固定根零步资格\n\n"
    if result is None:
        status["qualification_state"] = "ZERO_STEP_INCOMPLETE"
        return title + "零步缺测，保留初始化意图、执行记录和原始日志。 [执行](EXECUTION.json)\n"
    failed = [name for name, passed in result["gates"].items() if not passed]
    pair = [RUN / f"{role}_factory" / "ZERO_STEP.json" for role in ROLES]
    if pair[0].read_bytes() != pair[1].read_bytes():
        failed.append("zero_step_snapshot_mismatch")
    status["qualification_state"] = "CLOSED_ZERO_STEP_FAILURE" if failed else "ZERO_STEP_PASS"
    if failed:
        cycle.write(DOC / "CLOSED_ROOT.json", dict(root=cycle.read(ROOT_FILE), failed_gates=failed))
    residual = max(row["residual_m"] for row in result["rays"])
    return (title + f"通过 {sum(result['gates'].values())}/{len(result['gates'])} 门，失败门 {failed}。"
            f"全车场界余量 {result['boundary_m']:.8f} 米，48 束最大距离残差 {residual*1e6:.3f} 微米。"
            f"主冷各一次原生初始化、{result['scratch_probes']} 个独立临时探针。"
            "零物理步、端点和学习。 [执行](EXECUTION.json)\n")


if __name__ == "__main__":
    mode, = sys.argv[1:]
    with patch.object(cycle, "READBACK", static.VOLUME):
        if mode == "register":
            register()
        elif mode == "close":
            cycle.close(DOC, RUN, ENTRY, findings)
        elif mode == "recover_backup":
            cycle.archive(DOC, RUN, ENTRY, recovery=True)
        else:
            cycle.run_worker(DOC, RUN, ENTRY, mode, solve)
