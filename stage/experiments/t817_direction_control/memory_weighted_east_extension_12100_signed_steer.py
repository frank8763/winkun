"""Fixed earlier fork on the same two-cylinder archive, with measured wheels."""

from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_east_extension_13900_signed_steer as previous

cycle, pair, core = previous.cycle, previous.pair, previous.core
shared, north, replay = previous.shared, previous.north, previous.replay
crossover, east, lifecycle = previous.crossover, previous.east, previous.lifecycle
require, ContractViolation, digest = previous.require, previous.ContractViolation, previous.digest
HISTORY = previous.HISTORY
DECISION, HOLD, CAP = 121, previous.HOLD, previous.CAP
FORK, RESUME = DECISION * HOLD, (DECISION + 1) * HOLD
ENTRY = Path(__file__).resolve()
DOC = cycle.DOC / "east_extension_12100_signed_steer"
RUN = cycle.RUN / DOC.name
PREP = RUN.with_name(DOC.name + "_preflight")
DRAFT = cycle.DOC / "EAST_EXTENSION_12100_SIGNED_STEER_PREREG_DRAFT.md"
UNIT = "stage-east-extension-12100-signed-steer.service"
REGISTRATION = DOC / "AUTHORIZATION.json"
LAUNCH_AUTHORIZATION = DOC / "NATIVE_LAUNCH_AUTHORIZATION.json"
LOCK, VERIFICATION = PREP / "NATIVE_INPUT_LOCK.json", PREP / "PREFLIGHT.json"
BUDGET = shared.BUDGET | dict(max_replay_per_arm=FORK, max_autonomous_per_arm=CAP - RESUME)
RESOURCES = shared.RESOURCES
PACKET_SHA = "3440caa91ff5ec63bcf364f1043c6c1d4e98cc5fd436ed0dc19efd81f6e1ca72"
HOLD_SHA = "6dd2f0951b6ab9344ba3c03a550c6ae08206823cbfb55f02372c0386d863cdf0"
ACTION_SHAS = (
    "852bcfd08d45893fab01ed9c46bbe22cc086c4ede6833326d26d2eee0db462c3",
    "3cc2de22881f5f879052685183a90dba0f998a07f24ada14905ec891393ef211",
    "e24b9e7915b7b88b91a3a2aca122fa16593edb642b7629bebf5f76f79402990c",
)
BOUNDARIES = dict(DECISION=DECISION, FORK=FORK, RESUME=RESUME, HOLD_SHA=HOLD_SHA, ACTION_SHAS=ACTION_SHAS)
MODEL = cycle.ROOT / "stage/runtime/mk-mini/training/e2e_phase10_lidar_v1/assets/phase10_original_scene.mjb"
TOPOLOGY = cycle.RUN / "vehicle_geometry_topology" / "main_result.json"
job, direct_proposal, check_integral = previous.job, previous.direct_proposal, previous.check_integral
original_run_holds, original_collect = previous.run_holds, shared.collect


def source_inputs():
    root, source, _, parent, paths = previous.source_inputs()
    require(cycle.file_sha(DRAFT) == "5b1068477420f96bd3e3204b39c8348b7185d1940464e9a8ee6d387471fd665f", "fixed_draft")
    trace = source["trace"]
    require(digest(trace["packets"][DECISION]) == PACKET_SHA
            and trace["digests"][DECISION - 1].tobytes().hex() == HOLD_SHA, "fixed_12100_prefix")
    commands = []
    nominal = trace["actions"][DECISION]
    for delta in (-.03, .03):
        command = nominal.copy()
        command[1] = np.float32(np.clip(float(nominal[1]) + delta, -1., 1.))
        commands.append(command)
    require(tuple(map(digest, (nominal, *commands))) == ACTION_SHAS, "fixed_12100_commands")
    baseline = [previous.RUN/"main_result.json", *[previous.RUN/f"arm_{arm}"/name
                for arm in (1, 2) for name in ("physics.npz", "episode.npz")]]
    index = cycle.verified_index(previous.DOC, baseline)
    require(cycle.file_sha(index[0]) == "48bac36a5d73495e9da60f2df5c86707e7022b4a443786a5039cf7bdc2937304",
            "fixed_late_timing_baseline")
    paths.extend([DRAFT, MODEL, TOPOLOGY, *baseline, *index,
                  *cycle.verified_index(cycle.DOC/"vehicle_geometry_topology", [TOPOLOGY])])
    return root, source, commands, parent, paths


def contexts_for(source, commands, proof):
    with patch.multiple(previous, **BOUNDARIES):
        return previous.contexts_for(source, commands, proof)


def check_fork(state, source, snapshot):
    with patch.multiple(previous, **BOUNDARIES):
        previous.check_fork(state, source, snapshot)


def run_holds(*args):
    with patch.multiple(previous, **BOUNDARIES):
        original_run_holds(*args)


def model_receipt(model, vehicle, posts):
    ids = sorted(set(vehicle) | {model.geom(p["name"]).id for p in posts})
    names = ("geom_bodyid", "geom_pos", "geom_quat", "geom_type", "geom_size", "geom_rbound",
             "geom_contype", "geom_conaffinity")
    result = {name: digest(getattr(model, name)[ids]) for name in names}
    for name in ("body_parentid", "body_pos", "body_quat", "jnt_bodyid", "jnt_type", "jnt_axis", "jnt_pos", "jnt_qposadr"):
        result[name] = digest(getattr(model, name))
    return dict(qpos_width=model.nq, vehicle=list(vehicle),
                posts={p["name"]: model.geom(p["name"]).id for p in posts}, sha256=result)


def contacts(env):
    model, data, robot = env.model, env.data, env.robot_body_ids
    values = []
    for contact in data.contact[:data.ncon]:
        first, second = int(contact.geom1), int(contact.geom2)
        a, b = (int(model.geom_bodyid[i]) in robot for i in (first, second))
        if a != b:
            body, other = (first, second) if a else (second, first)
            label = f"{model.geom(other).name} {model.body(int(model.geom_bodyid[other])).name}".lower()
            if not any(word in label for word in ("floor", "ground", "plane")):
                values.append(dict(vehicle_geom=body, other_geom=other, other_name=model.geom(other).name,
                                   distance_m=float(contact.dist)))
    return values


def collect(auth, root, context, session, integration, actor, torch, folder, guard):
    env = session.env
    ids = [row["id"] for row in cycle.read(TOPOLOGY)["geometries"]]
    actual = [i for i, body in enumerate(env.model.geom_bodyid) if int(body) in env.robot_body_ids
              and (env.model.geom_contype[i] or env.model.geom_conaffinity[i])]
    require(ids == actual and env.model.nq == 20 and
            [env.model.joint(name).qposadr.item() for name in ("left_front_steer_joint", "right_front_steer_joint")]
            == [7, 9], "wheel_qpos_layout")
    cycle.write(folder / "WHEEL_MODEL.json", model_receipt(env.model, ids, root["posts"]))
    terminal = None
    with (folder / "wheel_qpos.f64").open("xb") as output:
        def recorded_holds(*args):
            original_charge = session.physics

            def charge():
                nonlocal terminal
                output.write(np.asarray(env.data.qpos[7:13], dtype="<f8").tobytes())
                if session.info.get("collision"):
                    terminal = dict(step=session.steps, raw_collision=True,
                                    raw_arrival=bool(session.info.get("reach_goal")),
                                    raw_timeout=bool(session.trunc), pairs=contacts(env))
                original_charge()

            session.physics = charge
            try:
                return run_holds(*args)
            finally:
                session.physics = original_charge

        with patch.object(shared, "run_holds", recorded_holds):
            failure = original_collect(auth, root, context, session, integration, actor, torch, folder, guard)
    cycle.write(folder / "CONTACT.json", dict(collision_step=terminal))
    return failure


def execute(auth, root, contexts, logic, session_type, worker, guard):
    with patch.multiple(previous, RUN=RUN), patch.object(shared, "collect", collect):
        previous.execute(auth, root, contexts, logic, session_type, worker, guard)


def locked_contract(allow_launch=False):
    if allow_launch:
        require(REGISTRATION.is_file() and LAUNCH_AUTHORIZATION.is_file(), "separate_native_authorization_required")
    require(not (PREP / "FAILED_PREFLIGHT.json").exists(), "failed_preflight_receipt")
    lock, proof = cycle.read(LOCK), cycle.read(VERIFICATION)
    require(lock["state"] == "EAST_12100_INPUTS_LOCKED" and lock["runtime_versions"] == crossover.runtime_versions()
            and proof["state"] == "EAST_12100_ZERO_PHYSICS_PASS" and proof["main_cold_byte_identical"]
            and proof["input_lock_sha256"] == cycle.file_sha(LOCK) and proof["budget"] == BUDGET
            and proof["native_initializations"] == proof["native_physics_steps"] == proof["optimizer_updates"] == 0,
            "sealed_zero_physics_preflight")
    for role in ("main", "audit"):
        require(cycle.file_sha(PREP / f"{role}_result.json") == proof["role_result_sha256"], "preflight_role_result")
    shared.verify_pins(lock["inputs_sha256"])
    root, source, commands, parent, _ = source_inputs()
    contexts = contexts_for(source, commands, proof["policy"])
    arms = [dict(job(c["arm"]), command_sha256=c["command_sha256"], executed_command=c["command"].tolist())
            for c in contexts]
    config = dict(state="REGISTERED", unit=UNIT, root_id=root["id"], seed=root["seed"], goal=root["goal"],
                  authorization_scope="registration_only", scene_and_reset=source["reset"], arms=arms,
                  policies=parent["policies"], height_domain=parent["height_domain"],
                  fork_step=FORK, fork_decision=DECISION, autonomous_after_step=RESUME,
                  draft_sha256=cycle.file_sha(DRAFT), input_lock_sha256=cycle.file_sha(LOCK),
                  verification_sha256=cycle.file_sha(VERIFICATION), pinned_paths=len(lock["inputs_sha256"]),
                  **BUDGET, **RESOURCES, inputs_sha256=lock["inputs_sha256"])
    if allow_launch:
        registered = cycle.read(REGISTRATION)
        require(all(registered.get(k) == value for k, value in config.items())
                and registered["native_launch_authorized"] is False, "registered_east_contract")
        require(cycle.read(LAUNCH_AUTHORIZATION) == dict(state="AUTHORIZED", unit=UNIT,
                registration_sha256=cycle.file_sha(REGISTRATION), verification_sha256=cycle.file_sha(VERIFICATION),
                max_native=2, max_physics=69_394), "separate_launch_authorization")
        config["inputs_sha256"] = config["inputs_sha256"] | {
            pair.relative(path): cycle.file_sha(path) for path in (REGISTRATION, LAUNCH_AUTHORIZATION, LOCK, VERIFICATION)}
    return config, root, contexts


def findings(result, status):
    lines = ["# 东界外错位双柱第 12,100 步正负转向复验", ""]
    status["qualification_state"] = result["interpretation"] if result else "incomplete_pair"
    if result is None:
        return "\n".join(lines + ["执行或独审未完成，已保留原件与步账。", ""])
    status.update(native_physics_steps=result["native_physics_steps"],
                  native_attempts=sum(row["attempted"] for row in result["arms"]),
                  native_physics_steps_by_arm=[row["physics"] for row in result["arms"]])
    lines.extend(["标称归档 T786 在 16,211 步原生碰撞。", "", "| 扰动臂 | 原生终局 | 步数 |",
                  "| --- | --- | ---: |"])
    lines.extend(f"| {row['kind']} | {row['outcome']} | {row['physics']} |" for row in result["arms"])
    lines.extend(["", f"合计 {result['native_physics_steps']:,} 步。判读为 {result['interpretation']}。", ""])
    return "\n".join(lines)


def main(mode):
    import memory_weighted_north_wall_800_first_steer_audit as lifecycle_audit
    from memory_weighted_east_extension_12100_signed_steer_audit import audit_pair

    with patch.multiple(lifecycle, DOC=DOC, RUN=RUN, ENTRY=ENTRY, UNIT=UNIT,
                        REGISTRATION=REGISTRATION, LAUNCH_AUTHORIZATION=LAUNCH_AUTHORIZATION,
                        locked_contract=locked_contract, execute=execute, findings=findings), patch.object(
                            lifecycle_audit, "audit_pair", audit_pair):
        lifecycle.main(mode)


if __name__ == "__main__":
    mode, = sys.argv[1:]
    main(mode)
