"""Qualify the eastbound scene and observations without stepping physics."""

import json
from pathlib import Path
import sys
from unittest.mock import patch

import memory_weighted_north_shallow_three_posts_zero as established
import memory_weighted_short_eastbound_tandem_post_box_static as static


cycle, core, construction = established.cycle, established.core, established.construction
DOC = cycle.DOC / "short_eastbound_tandem_post_box_zero_step"
RUN = cycle.RUN / DOC.name
ENTRY = Path(__file__).resolve()
ROOT_FILE = DOC / "ROOT.json"
STATIC_CONTRACT = DOC / "STATIC_CONTRACT.json"
ROLES = ("main", "audit")
native_open = construction.open_training_session
native_contacts = established.physical_controls


def with_locations(root):
    return dict(root, obstacles={name: dict(shape, xy=shape["center_xyz_m"][:2])
                                for name, shape in root["obstacles"].items()})


def open_training_session(session_type, worker, job, root, guard, charge, audit, *, evidence_folder):
    return native_open(session_type, worker, job, with_locations(root), guard, charge, audit,
                       evidence_folder=evidence_folder)


def physical_controls(env, root, mujoco, guard):
    return native_contacts(env, with_locations(root), mujoco, guard)


def static_contract(root, report):
    assert report["root"] == root["id"] and report["static_qualified"] and report["equal_to_locked_nomination"]
    old, _, _, _ = static.candidate.west.previous.geometry_sources("main")
    layout = dict(old)
    for name, shape in root["obstacles"].items():
        previous = old[name]
        assert (previous["position"], previous["kind"], previous["size"], previous["quaternion"]) == (
            shape["old_center_xyz_m"], shape["kind"], shape["size"], shape["quaternion_wxyz"])
        layout[name] = dict(previous, position=shape["center_xyz_m"])
    payload = json.dumps(layout, sort_keys=True, separators=(",", ":")).encode()
    assert core.sha(payload) == root["layout_sha256"]
    packet = report["packets"][0]
    assert packet["progress_m"] == 0 and len(packet["first_returns"]) == 48
    hits = [dict(index=beam["beam"], distance_m=beam["meters"], first_surface=beam["obstacle"])
            for beam in packet["first_returns"]]
    assert [row["index"] for row in hits] == list(range(48))
    return dict(root=root["id"], static_qualified=True, obstacle_layout=layout,
                packets=[dict(origin_xyz_m=packet["sensor_xyz_m"], first_returns=hits)])


def register():
    cycle.quiet()
    assert not RUN.exists() and not (DOC / "AUTHORIZATION.json").exists()
    approved = cycle.verified_close(static.DOC)
    assert approved["qualification_state"] == "STATIC_PASS_PENDING_ZERO_STEP"
    assert approved["state"] == "INDEPENDENT_AUDIT_PASS" and approved["main_and_cold_byte_identical"]
    approved_paths = [static.RUN / f"{role}_result.json" for role in ROLES]
    assets = [static.ROOT, *approved_paths, static.DOC / "EXECUTION.json", static.DOC / "AUTHORIZATION.json"]
    inputs = set(assets) | set(cycle.verified_index(static.DOC, assets))
    assert approved_paths[0].read_bytes() == approved_paths[1].read_bytes()
    root = cycle.read(static.ROOT)
    contract = static_contract(root, cycle.read(approved_paths[0]))
    if not ROOT_FILE.exists():
        with ROOT_FILE.open("xb") as file:
            file.write(static.ROOT.read_bytes())
    if not STATIC_CONTRACT.exists():
        cycle.write(STATIC_CONTRACT, contract)
    assert ROOT_FILE.read_bytes() == static.ROOT.read_bytes() and cycle.read(STATIC_CONTRACT) == contract
    inputs.update((ROOT_FILE, STATIC_CONTRACT))
    past = established.DOC
    status = cycle.verified_close(past)
    assert status["qualification_state"] == "ZERO_STEP_PASS"
    past_auth, past_result = past / "AUTHORIZATION.json", established.RUN / "main_result.json"
    inputs.update((past_auth, past_result, *cycle.verified_index(past, (past_auth, past_result))))
    known = cycle.read(past_auth)
    reset = cycle.read(past_result)["reset"]
    scenes = {*known["known_scenes"], reset["scene_sha256"], root["baseline_scene_sha256"]}
    integrals = {*known["known_integrals"], reset["integration_sha256"]}
    for name, digest in root["inputs_sha256"].items():
        path = cycle.ROOT / name
        assert not any(token in name for token in cycle.FORBIDDEN)
        assert cycle.file_sha(path) == digest, name
        inputs.add(path)
    for name, digest in known["inputs_sha256"].items():
        if name.endswith((".py", ".xml")):
            path = cycle.ROOT / name
            assert not any(token in name for token in cycle.FORBIDDEN)
            assert cycle.file_sha(path) == digest, name
            inputs.add(path)
    cfg = dict(root_file=str(ROOT_FILE.relative_to(cycle.ROOT)), evaluation_ids=root["role_manifest"],
               known_scenes=sorted(scenes), known_integrals=sorted(integrals),
               static=dict.fromkeys(ROLES, str(STATIC_CONTRACT.relative_to(cycle.ROOT))))
    cycle.register(DOC, RUN, ENTRY, "stage-short-eastbound-tandem-post-box-zero", cfg, inputs, zero=True)


def solve(auth, role):
    with patch.multiple(established, DOC=DOC, RUN=RUN, ROOT_FILE=ROOT_FILE, physical_controls=physical_controls):
        with patch.object(construction, "open_training_session", open_training_session):
            result = established.solve(auth, role)
    result["state"] = "SHORT_EASTBOUND_ZERO_AUDITED"
    return result


def findings(result, status):
    title = "# 东向 2.40 米固定布局零步资格\n\n"
    if result is None:
        status["qualification_state"] = "ZERO_STEP_INCOMPLETE"
        return title + "零步结果缺测。保存初始化意图、原始日志和执行状态。 [执行](EXECUTION.json)\n"
    failed = [name for name, passed in result["gates"].items() if not passed]
    status["qualification_state"] = "CLOSED_ZERO_STEP_FAILURE" if failed else "ZERO_STEP_PASS"
    if failed:
        cycle.write(DOC / "CLOSED_ROOT.json", dict(root=cycle.read(ROOT_FILE), failed_gates=failed))
    pair = [RUN / f"{role}_factory" / "ZERO_STEP.json" for role in ROLES]
    assert pair[0].read_bytes() == pair[1].read_bytes()
    residual = max(row["residual_m"] for row in result["rays"])
    return (title + f"通过 {sum(result['gates'].values())}/{len(result['gates'])} 门，失败门 {failed}。"
            f"全车场界余量 {result['boundary_m']:.8f} 米。48 束最大距离残差 {residual*1e6:.3f} 微米。"
            "主冷各一次初始化、三个临时探针，完整积分、历史和首包逐字节一致。"
            "新增物理步、端点和学习为零。 [执行](EXECUTION.json)\n")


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
