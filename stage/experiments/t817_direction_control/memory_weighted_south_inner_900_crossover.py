"""Register the fixed South Inner crossover and verify its offline handoffs."""

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

import numpy as np

import memory_weighted_south_inner_8200 as replay
from g_seed0_pressure import modules

cycle, core, pair = replay.cycle, replay.core, replay.pair
supervisor = core.supervisor
DOC = cycle.DOC / "south_inner_900_crossover"
RUN = cycle.RUN / DOC.name
PARENT = cycle.DOC / "south_inner_3600_curriculum_ppo"
PARENT_RUN = cycle.RUN / PARENT.name
DRAFT = cycle.DOC / "SOUTH_INNER_900_CROSSOVER_PREREG_DRAFT.md"
ROOT_FILE = cycle.DOC / "south_inner_terminal_wall_static" / "ROOT.json"
UNIT = "stage-south-inner-900-crossover.service"
REGISTRATION = DOC / "AUTHORIZATION.json"
CAP, HOLD, FORK = replay.CAP, replay.HOLD, 9
FORK_STEP = FORK * HOLD
ROLES = ("audit", "main")
CPUS = {"main": 14, "audit": 15}
PREFIX_FILES = (*replay.FILES, "PHYSICS_COUNT.u8", "CONSTRUCTION.json", "RESET_INTENT.json")


def rel(path):
    return str(path.relative_to(cycle.ROOT))


def quiet():
    cycle.quiet()
    assert not RUN.exists() and not (DOC / "LAUNCH.json").exists()
    assert cycle.service.properties(UNIT, ("MainPID", "ActiveState")) == {
        "MainPID": "0", "ActiveState": "inactive"
    }


def parent_inputs():
    status = cycle.verified_close(PARENT, backup=False)
    parent_args = PARENT / "AUTHORIZATION.json"
    paths = [parent_args, PARENT / "EXECUTION.json"]
    for role in ROLES:
        paths.extend((PARENT_RUN / f"{role}_result.json", PARENT_RUN / role / "RESULT.json",
                      PARENT_RUN / role / "batch_2.pt", PARENT_RUN / role / "batch_2.json"))
        paths.extend(PARENT_RUN / role / "eval_south_prefix" / file for file in PREFIX_FILES)
    paths.extend(PARENT / name for name in ("LAUNCH.json", "TRANSPORT_LAUNCH.json", "TRANSPORT_RECOVERY_LAUNCH.json"))
    paths.extend(cycle.verified_index(PARENT, paths))
    assert str(status["supervisor_startticks"]) != cycle.service.startticks(status["supervisor_pid"])
    assert status["main_and_cold_byte_identical"] and status["state"] == "INDEPENDENT_AUDIT_PASS"
    for role in ROLES:
        assert cycle.file_sha(PARENT_RUN / f"{role}_result.json") == status["result_sha256"]
    return cycle.read(parent_args), paths


def archived_prefix(role, root):
    source = PARENT_RUN / role / "eval_south_prefix"
    attempt = cycle.read(source / "ATTEMPT.json")
    intent = cycle.read(source / "RESET_INTENT.json")
    assert (intent["root"], intent["seed"], intent["cap"]) == (root["id"], root["seed"], CAP)
    assert attempt["key"] == "south" and attempt["prefix"] == FORK - 1 and attempt["seed"] is None
    trace = pair.load_npz(source / "commands.npz")
    episode = pair.load_npz(source / "episode.npz")
    fork = pair.load_npz(source / "fork.npz")
    physics = pair.load_npz(source / "physics.npz")
    account = cycle.read(source / "ACCOUNT.json")
    packets, actions = trace["packets"], trace["actions"]
    reset = attempt["reset"]
    assert core.sha(packets[0].tobytes()) == reset["initial120_sha256"]
    assert core.sha(episode["initial_native_integration"].tobytes()) == reset["integration_sha256"]
    assert episode["scene"].item() == reset["scene_sha256"] and episode["goal"].tolist() == root["goal"]
    assert packets.dtype == np.float32 and packets.shape[1:] == (120,)
    assert trace["starts"][:FORK+1].tolist() == list(range(0, FORK_STEP + HOLD, HOLD))
    assert episode["native_counts"][:FORK].tolist() == [HOLD] * FORK
    assert core.same(episode["states"][:FORK+1], packets[:FORK+1])
    assert core.same(episode["actions"][:FORK], actions[:FORK])
    assert core.same(packets[FORK, 117:119], actions[FORK-1])
    assert core.same(episode["next_states"][FORK-1], packets[FORK])
    assert core.same(fork["packet"], packets[FORK-1])
    assert fork["integration"].shape == (203,) and abs(fork["clock_s"].item() - 1.6) < 1e-8
    assert not trace["stochastic"][:FORK+1].any() and not episode["end_flags"][:FORK].any()
    assert not physics["flags"][:-1].any()
    last_flags = [0, 1, 0, 0] if role == "audit" else [1, 0, 0, 1]
    assert physics["flags"][-1].tolist() == last_flags
    assert episode["end_flags"][-1].tolist() == last_flags[:3]
    assert account["physics"] == len(physics["flags"]) == (11194 if role == "audit" else 20939)
    assert (source / "PHYSICS_COUNT.u8").read_bytes() == bytes([1]) * account["physics"]
    batch = source.parent / "batch_2.pt"
    meta = cycle.read(batch.with_suffix(".json"))
    assert cycle.file_sha(batch) == meta["model_file_sha256"]
    assert meta["after"] == attempt["policy"] == cycle.read(source.parent / "RESULT.json")["final_policy"]
    return dict(role=role, source=source, trace=trace, episode=episode, fork=fork, physics=physics,
                reset=reset, batch=batch, meta=meta, steps=account["physics"])


def paired_inputs():
    root = cycle.read(ROOT_FILE)
    assert root["split"] == "training_only" and root["seed"] == 202612099918
    assert root["goal"] == [-3.75, -3.25] and (root["cap"], root["hold_physics_steps"]) == (CAP, HOLD)
    assert root["physics_step_s"] == .002
    audit, main = sources = [archived_prefix(role, root) for role in ROLES]
    assert audit["reset"] == main["reset"]
    for field, count in (("packets", FORK), ("actions", FORK-1), ("digests", FORK-1)):
        assert core.same(audit["trace"][field][:count], main["trace"][field][:count])
    for name, value in audit["fork"].items():
        assert core.same(value, main["fork"][name]), name
    assert core.same(audit["physics"]["poses"][:, :800], main["physics"]["poses"][:, :800])
    trace = audit["trace"]
    observed = [cycle.file_sha(ROOT_FILE), cycle.file_sha(PARENT / "RESTORE_INDEX.json"),
                trace["digests"][FORK-2].tobytes().hex(), core.sha(trace["packets"][FORK-1].tobytes())]
    arms = []
    for i, (source, receiver) in enumerate(zip(sources, reversed(sources), strict=True), 1):
        trace = source["trace"]
        hold = trace["digests"][FORK-1].tobytes().hex()
        packet = core.sha(trace["packets"][FORK].tobytes())
        observed.extend((hold, packet))
        arms.append(dict(arm=i, prefix=rel(source["source"]),
                         decision_8_drive_steer=trace["actions"][FORK-1].tolist(),
                         hold_8_sha256=hold, packet_9_sha256=packet,
                         continuation_checkpoint=rel(receiver["batch"]),
                         continuation_checkpoint_sha256=receiver["meta"]["model_file_sha256"],
                         continuation_policy_sha256=receiver["meta"]["after"],
                         original_terminal="arrival" if i == 1 else "collision",
                         original_terminal_step=source["steps"]))
    for source in sources:
        observed.extend((source["meta"]["model_file_sha256"], source["meta"]["after"]))
    assert observed == re.findall(r"`([a-f0-9]{64})`", DRAFT.read_text())
    assert arms[0]["packet_9_sha256"] != arms[1]["packet_9_sha256"]
    return root, sources, arms


def register(logic):
    quiet()
    parent, paths = parent_inputs()
    root, sources, arms = paired_inputs()
    base_protocol = Path(logic.L.C.BASE)
    base = cycle.read(base_protocol)["initial"]
    base_checkpoint = Path(base["path"])
    for path in (core.ADAPTED, base_checkpoint):
        assert cycle.file_sha(path) == parent["inputs_sha256"][rel(path)]
    assert base["sha256"] == logic.L.C.LOCK and base["policy_hash"] == parent["policies"][0]
    paths.extend((Path(__file__).resolve(), Path(logic.__file__), DOC / "PROTOCOL.md", DRAFT, ROOT_FILE,
                  base_protocol, base_checkpoint, core.ADAPTED))
    for module in tuple(sys.modules.values()):
        path = Path(str(getattr(module, "__file__", ""))).resolve()
        if path.suffix == ".py" and path.is_relative_to(cycle.ROOT) and path.is_file():
            paths.append(path)
    assert not any(word in rel(path) for path in paths for word in cycle.FORBIDDEN)
    pins = {rel(path): cycle.file_sha(path) for path in sorted(set(paths))}
    assert CAP == 34697 and FORK_STEP == 900 and divmod(CAP-FORK_STEP, HOLD) == (337, 97)
    cycle.write(REGISTRATION, dict(state="REGISTERED", unit=UNIT,
        registered_utc=datetime.now(timezone.utc).isoformat(),
        authorization_scope="registration_and_zero_physics_preflight", native_launch_authorized=False,
        root_file=rel(ROOT_FILE), root_id=root["id"], seed=root["seed"], goal=root["goal"],
        scene_and_reset=sources[0]["reset"], policies=parent["policies"],
        height_domain=parent["height_domain"],
        arms=arms, fork_step=FORK_STEP, handoff_decision=FORK, initial_history_decisions=list(range(FORK)),
        max_native=2, max_continuations=2, max_physics=2*CAP, max_physics_per_arm=CAP,
        max_replay_per_arm=FORK_STEP, max_autonomous_per_arm=CAP-FORK_STEP, tail_hold_steps=97,
        max_optimizer_steps=0, role_cpus=CPUS, threads_per_role=1, smt_isolation_seconds=30,
        memory_max_bytes=8*2**30, swap_max_bytes=0,
        admission_limit_s=120, role_limit_s=370, total_computation_limit_s=520,
        run_bytes_max=18*2**20, max_file_bytes=8*2**20, min_free_bytes=40*2**30,
        global_guard_bytes=int(9.95*2**30), disk_reserve_bytes=128*2**20,
        transport_admission_limit_s=40, transport_limit_s=150, max_transport_recoveries=1,
        inputs_sha256=pins))
    print(f"Registered 2 fixed arms, {2*CAP} physics cap, {len(pins)} pinned inputs.")


def load_actors(logic, auth, sources):
    torch = logic.L.torch
    replay.install_offline_guard(logic)
    torch.optim.Optimizer.__init__ = core.forbid
    assert torch.get_num_threads() == 1 and not torch.cuda.is_initialized()
    _, _, backbone = core.load_models(logic, auth)
    actors = []
    for source in sources:
        saved = torch.load(source["batch"], map_location="cpu", weights_only=True)
        assert logic.L.M.digest(saved) == source["meta"]["state_sha256"]
        actor = logic.L.make_actor().eval().requires_grad_(False)
        logic.L.set_adapters(actor, saved["adapters"])
        assert actor.phash() == saved["policy"] == source["meta"]["after"]
        assert logic.L.M.L.fixed_hash(actor) == backbone
        actors.append(actor)
    return actors, backbone


def archived_handoff(actor, torch, packets, audit):
    replay.start_actor(actor)
    hidden = None
    states, actions, locations = [], [], []
    with torch.inference_mode():
        for packet in packets[:FORK+1]:
            if audit:
                normalized = actor.normalized(torch.from_numpy(packet[None]))
                encoded, hidden = actor.core(actor.encoder(normalized)[None], hidden)
                location = actor.location(encoded[0], normalized)[0].numpy().copy()
                command = location.clip(-1, 1).astype(np.float32)
            else:
                command, hidden = replay.step_actor(actor, torch, packet, hidden)
                location = actor.tape[-1]["locations"].copy()
                assert core.same(command, location.clip(-1, 1).astype(np.float32))
            states.append(hidden.numpy().copy())
            actions.append(command)
            locations.append(location)
    assert hidden.shape == (1, 1, 64) and hidden.dtype == torch.float64
    assert np.isfinite(states).all() and np.isfinite(locations).all()
    return states, actions, locations


def preflight(logic, role):
    quiet()
    auth = cycle.read(REGISTRATION)
    assert not auth["native_launch_authorized"] and auth["max_physics"] == 69394
    cpu = auth["role_cpus"][role]
    os.sched_setaffinity(0, {cpu})
    assert os.sched_getaffinity(0) == {cpu}
    cgroup_path = Path("/proc/self/cgroup").read_text().strip().removeprefix("0::").lstrip("/")
    cgroup = Path("/sys/fs/cgroup") / cgroup_path
    for name, limit in (("memory.max", auth["memory_max_bytes"]), ("memory.swap.max", auth["swap_max_bytes"])):
        assert int((cgroup / name).read_text()) == limit, name
    isolated = supervisor.wait_for_clear_cores(time.time() + auth["admission_limit_s"])
    used = int(subprocess.check_output(["du", "-sb", str(supervisor.RUNS)]).split()[0])
    free = shutil.disk_usage(cycle.ROOT).free
    assert used + auth["run_bytes_max"] + auth["disk_reserve_bytes"] < auth["global_guard_bytes"]
    assert free > auth["min_free_bytes"]
    for name, expected in auth["inputs_sha256"].items():
        assert cycle.file_sha(cycle.ROOT / name) == expected, name
    _, sources, arms = paired_inputs()
    assert arms == auth["arms"]
    actors, backbone = load_actors(logic, auth, sources)
    results = []
    for source, original, receiver, arm in zip(sources, actors, reversed(actors), arms, strict=True):
        supervisor.check_resources()
        trace, episode, fork = source["trace"], source["episode"], source["fork"]
        old_digest = replay.native.archive_hold_digest(episode, FORK-2, fork["integration"])
        assert old_digest == trace["digests"][FORK-2].tobytes().hex()
        torch = logic.L.torch
        old_states, old_actions, old_locations = archived_handoff(original, torch, trace["packets"], role == "audit")
        states, actions, locations = archived_handoff(receiver, torch, trace["packets"], role == "audit")
        assert all(core.same(a, b) for a, b in zip(states, old_states, strict=True))
        assert core.same(states[FORK-1], fork["hidden"])
        for k in (FORK-1, FORK):
            assert core.same(old_actions[k], trace["actions"][k])
            assert core.same(old_locations[k], trace["locations"][k])
        results.append(dict(arm=arm["arm"], continuation_policy_sha256=receiver.phash(),
            packet_9_sha256=arm["packet_9_sha256"], hidden_shape=list(states[FORK].shape),
            hidden_dtype=str(states[FORK].dtype),
            hidden_before_packet_9_sha256=core.sha(states[FORK-1].tobytes()),
            hidden_after_packet_9_sha256=core.sha(states[FORK].tobytes()),
            first_drive_steer=actions[FORK].tolist(),
            first_command_sha256=core.sha(actions[FORK].tobytes()),
            first_location_before_clip=locations[FORK].tolist(),
            original_drive_steer=old_actions[FORK].tolist()))
    assert results[0]["hidden_before_packet_9_sha256"] == results[1]["hidden_before_packet_9_sha256"]
    replay.check_final_hold()
    supervisor.check_resources()
    quiet()
    proof = dict(registration_sha256=cycle.file_sha(REGISTRATION), fixed_backbone_sha256=backbone,
                 native_initializations=0, native_physics_steps=0, optimizer_updates=0,
                 max_physics=auth["max_physics"], tail_hold_steps=97, arms=results)
    telemetry = dict(cpu=cpu, smt_isolated_seconds=isolated, runs_bytes=used, filesystem_free_bytes=free,
                     pid=os.getpid(), startticks=cycle.service.startticks(os.getpid()))
    if role == "main":
        cycle.write(DOC / "PREFLIGHT_MAIN.json", dict(proof=proof, resources=telemetry))
    else:
        main = cycle.read(DOC / "PREFLIGHT_MAIN.json")
        assert proof == main["proof"], "Independent archived-handoff calculation disagrees"
        assert cycle.service.startticks(main["resources"]["pid"]) != main["resources"]["startticks"]
        cycle.write(DOC / "PREFLIGHT.json", dict(state="ZERO_PHYSICS_PREFLIGHT_PASS",
            independent_bitwise_agreement=True, main_receipt_sha256=cycle.file_sha(DOC / "PREFLIGHT_MAIN.json"),
            **proof, resources={"main": main["resources"], "audit": telemetry}))
    print(json.dumps(proof))


if __name__ == "__main__":
    args = sys.argv[1:]
    assert args in (["register"], ["preflight", "main"], ["preflight", "audit"])
    _, logic, _, _ = modules()
    if args == ["register"]:
        os.sched_setaffinity(0, {CPUS["main"]})
        register(logic)
    else:
        preflight(logic, args[1])
