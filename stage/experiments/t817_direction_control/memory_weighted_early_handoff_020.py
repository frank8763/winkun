"""A separate one-hold handoff diagnostic using the frozen Stage pair."""

from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_north_south_prefix_native as native

pair, cycle, core = native.pair, native.cycle, native.core
extended, field = native.extended, native.field
archive_hold_digest, check_commands = native.archive_hold_digest, native.check_commands
ENTRY = Path(__file__).resolve()
DOC = cycle.DOC / "north_south_early_handoff_020"
RUN = cycle.RUN / DOC.name
FORK, FORK_TIME = 1, .2


def register():
    config, inputs = native.config_and_sources()
    for doc, run in ((native.ZERO_DOC, native.ZERO_RUN), (native.END_DOC, native.END_RUN)):
        inputs.update(native.pin_parent(doc, run))
    prior = cycle.read(native.END_RUN / "main_result.json")
    assert prior["same_prefix_verified_families"] == 2 and prior["same_prefix_eligible_pairs"] == 0
    originals = [native.ZERO_RUN / role / "ZERO_STEP.npz" for role in pair.KEYS]
    inputs.update(originals)
    inputs.update(cycle.verified_index(native.ZERO_DOC, originals))
    originals = [native.END_RUN / role / "FORK_STATE.npz" for role in pair.KEYS]
    inputs.update(originals)
    inputs.update(cycle.verified_index(native.END_DOC, originals))
    inputs.update({DOC / "LITERATURE.md", pair.DOC / "PROTOCOL.md"})
    config.update(fork_decision=FORK, fork_seconds=FORK_TIME, count_toward_eight_hold_qualification=False)
    cycle.register(DOC, RUN, ENTRY, "stage-memory-weighted-early-handoff-020", config, inputs, endpoints=True)


def describe(telemetry, goal, key):
    dx, dy = (np.asarray(goal) - telemetry[:, 2:4]).T
    w, x, y, z = telemetry[:, 5:9].T
    heading = np.arctan2(2 * (w*z + x*y), 1 - 2*(y*y + z*z))
    offset = np.arctan2(dy, dx) - heading
    distance = np.hypot(dx, dy)
    bearing_deg = np.degrees(np.arctan2(np.sin(offset), np.cos(offset)))

    def point(i):
        return dict(step=int(telemetry[i,0]), distance_m=round(float(distance[i]), 8),
                    bearing_deg=round(float(bearing_deg[i]), 6))

    best = int(distance.argmin())
    entries = np.flatnonzero(distance <= .65)
    result = dict(closest=point(best), final=point(-1), first_near=None, retreat=None,
                  returned_to_prior_minimum=None)
    if len(entries):
        first = int(entries[0])
        result["first_near"] = point(first)
        near = distance[first:]
        minima = np.minimum.accumulate(near)
        retreats = np.flatnonzero(near - minima >= .15)
        if len(retreats):
            r = int(retreats[0])
            result["retreat"] = point(first + r)
            result["returned_to_prior_minimum"] = bool((near[r+1:] <= minima[r]).any())
    if key == "north":
        abscissa = telemetry[:, 2]
        crossings = np.flatnonzero((abscissa[:-1] > 0.) & (abscissa[1:] <= 0.))
        result["wall_axis_crossing"] = None
        if len(crossings):
            i = int(crossings[0])
            fraction = abscissa[i]/(abscissa[i]-abscissa[i+1])
            cross_y = telemetry[i, 3] + fraction*(telemetry[i+1, 3]-telemetry[i, 3])
            result["wall_axis_crossing"] = dict(step_before=int(telemetry[i,0]),
                                                north_of_wall_m=round(float(cross_y - 5.), 8))
    return result


def collect(auth, role, _logic, _models, mix, root, reset, archive, folder, guard, worker, session):
    key, audit = pair.KEYS[role], role == "audit"
    donor = pair.DONORS[key]
    switch = 1 - donor
    fork = FORK
    native = worker["owner"].E.N.K
    assert core.inspect_reset(session) == reset
    original_step = session.step

    def weight_for(index, _fork, _value):
        return float(donor if index < fork else switch)

    def step(forced=None):
        decision = len(session.rows)
        if decision <= fork:
            assert session.steps == decision * 100
            assert core.same(session.packet(), archive["states"][decision])
        if decision < fork:
            assert core.same(forced, archive["actions"][decision])
        if decision == fork:
            assert not core.same(forced, archive["actions"][fork])
            assert core.same(np.asarray(session.digests), archive["hold_hash"][:fork])
            assert not session.done() and not session.env._collision()
            integration = native.R.integration(session.env).copy()
            assert integration.shape == (203,)
            assert session.env.frame_skip == 1 and abs(session.env.data.time - FORK_TIME) < 1e-8
            hp, hg, ht = session.w.get(session.env)
            for observed, saved in zip((hp, hg, ht), (archive[name][fork] for name in (
                    "history_poses", "history_goals", "history_times")), strict=True):
                assert core.same(observed, saved)
            pair.north.pack(folder / "FORK_STATE.npz", dict(integration=integration, packet=session.packet().copy(),
                hidden=mix.hidden.detach().cpu().numpy().copy(), history_poses=hp, history_goals=hg, history_times=ht,
                old_command=archive["actions"][fork], new_command=np.asarray(forced),
                clock_s=np.asarray(session.env.data.time), previous=session.previous.copy()))
        result = original_step(forced=forced)
        if decision < fork:
            assert core.same(session.digests[-1], archive["hold_hash"][decision]), (key, decision)
            assert not session.done()
        return result

    child_root = dict(root, fork_decision=fork)
    height = cycle.read(cycle.ROOT / auth["height_domain"][role])
    space = field(root)
    session.step = step
    try:
        with patch.object(pair.north, "whole_episode_weight", weight_for):
            extended.collect(session, worker, mix, child_root, switch,
                             (space["lower"], space["upper"]), height, folder, audit)
    finally:
        session.step = original_step


def verify(auth, auditing_role, role, logic, models, guard):
    audit = auditing_role == "audit"
    key = pair.KEYS[role]
    donor = pair.DONORS[key]
    k = FORK
    root, reset, records, old, old_steps = pair.sources(auth, key, audit)
    archive = records[donor]
    folder = RUN / role
    account = cycle.read(folder / "ACCOUNT.json")
    attempt = cycle.read(folder / "ATTEMPT.json")
    assert attempt["reset"] == reset and attempt["weight"] == 1 - donor
    commands = pair.load_npz(folder / "commands.npz")
    packets, actions, starts = (commands[name] for name in ("packets", "commands", "start_steps"))
    assert len(packets) == len(actions) == len(starts) == account["attempted_holds"]
    assert core.same(packets[1:,117:119], actions[:-1])
    np.testing.assert_array_equal(starts, 100*np.arange(len(starts)))
    assert core.same(packets[:k+1], archive["states"][:k+1])
    assert core.same(actions[:k], archive["actions"][:k])
    assert not core.same(actions[k], archive["actions"][k])
    assert core.same(commands["completed_hold_hashes"][:k], archive["hold_hash"][:k])
    fork = pair.load_npz(folder / "FORK_STATE.npz")
    assert core.same(fork["packet"], packets[k]) and core.same(fork["previous"], actions[k-1])
    for name in ("history_poses", "history_goals", "history_times"):
        assert core.same(fork[name], archive[name][k])
    assert core.same(fork["new_command"], actions[k]) and core.same(fork["old_command"], archive["actions"][k])
    assert abs(float(fork["clock_s"]) - FORK_TIME) < 1e-8
    assert archive_hold_digest(archive, k-1, fork["integration"]) == archive["hold_hash"][k-1].tobytes().hex()
    hidden = check_commands(logic, models, packets, actions, donor, k, guard)
    assert core.same(fork["hidden"], hidden)
    check_commands(logic, models, archive["states"], archive["actions"], donor, len(archive["actions"]), guard)

    height = cycle.read(cycle.ROOT / auth["height_domain"][auditing_role])
    space = field(root)
    telemetry = np.fromfile(folder / "physics.f64", dtype="<f8").reshape(-1, extended.ROW_SIZE)
    assert len(telemetry) == account["physics"] <= root["cap"]
    assert 1 <= len(telemetry)-int(starts[-1]) <= 100
    np.testing.assert_array_equal(telemetry[:,0], np.arange(1, len(telemetry)+1))
    np.testing.assert_allclose(telemetry[:,1], telemetry[:,0]*.002, rtol=0., atol=1e-8)
    assert not telemetry[:-1,16:].any()
    home = np.asarray(height["reference_joint_positions"])
    for index, row in enumerate(telemetry):
        if index % 128 == 0:
            guard()
        event = extended.check_row(row, home, height["domain"], (space["lower"],space["upper"]), audit)
        if index < len(telemetry)-1:
            assert not extended.inadmissible(event)
    assert account["last_step"] == event
    complete = folder / "complete_episode.npz"
    outcome = "missing"
    assert complete.exists() != extended.inadmissible(event)
    if complete.exists():
        episode = pair.load_npz(complete)
        assert core.same(episode["fork_integration"], fork["integration"])
        assert core.same(episode["initial_native_integration"], archive["initial_native_integration"])
        assert core.same(episode["actions"], actions) and core.same(episode["states"], packets)
        assert core.same(episode["hold_hash"], commands["completed_hold_hashes"])
        assert episode["scene"].item() == reset["scene_sha256"] and episode["goal"].tolist() == reset["goal_xy"]
        assert not episode["end_flags"][:-1].any()
        flags = episode["end_flags"][-1].tolist()
        assert flags == [int(event["raw_collision"]), int(event["raw_arrival"]), int(event["raw_timeout"])]
        assert sum(flags) == 1 and int(episode["native_counts"].sum()) == len(telemetry)
        outcome = ("collision","arrival","timeout")[flags.index(1)]
    elif event["boundary_sides"]:
        outcome = "boundary"
    elif event["domain"] and event["domain"] != ["missing"]:
        outcome = "posture_domain_exit"

    payload = pair.query(dict(states=packets, actions=actions), audit)
    assert payload == pair.query(archive, not audit) and len(payload) == 968
    progress = describe(telemetry, root["goal"], key)
    return dict(key=key, root=root["id"], donor=pair.POLICY_ORDER[donor], switch_to=pair.POLICY_ORDER[1-donor],
                archived_outcome=old[donor], archived_physics=old_steps[donor], continued_outcome=outcome,
                physics=len(telemetry), fork_step=k*100, matched_holds=k, prefix_verified=True,
                qualifies_pair=outcome=="arrival", progress=progress, query_sha256=core.sha(payload),
                fork_integration_sha256=core.sha(fork["integration"].tobytes()),
                fork_sha256=cycle.file_sha(folder / "FORK_STATE.npz"), commands_sha256=cycle.file_sha(folder / "commands.npz"),
                telemetry_sha256=cycle.file_sha(folder / "physics.f64"), last_step=event)



def solve(auth, role):
    assert auth["fork_decision"] == FORK and auth["fork_seconds"] == FORK_TIME
    assert auth["count_toward_eight_hold_qualification"] is False
    with patch.object(pair, "FORK", FORK), patch.multiple(
            native, END_RUN=RUN, collect=collect, verify=verify):
        result = native.endpoint_solve(auth, role)
    result["diagnostic_safe_arrivals"] = result.pop("same_prefix_eligible_pairs")
    result["matched_families"] = result.pop("same_prefix_verified_families")
    for arm in result["families"]:
        arm["diagnostic_safe_arrival"] = arm.pop("qualifies_pair")
    result.update(state="EARLY_HANDOFF_020_DIAGNOSTIC_AUDITED", eight_hold_qualification_pairs_added=0)
    return result


def findings(result, status):
    if result is None:
        return "# 0.2 秒提前接管诊断缺测\n\n保留原始尝试和执行日志。 [执行](EXECUTION.json)\n"
    status.update(native_attempts=result["native_attempts"], eight_hold_qualification_pairs_added=0)
    names = {"north":"北墙", "south":"南内带"}
    outcomes = dict(arrival="安全到达", collision="碰撞", timeout="超时", boundary="场界截停",
                    posture_domain_exit="姿态超域", missing="缺测")
    lines = ["# 南北两家族的 0.2 秒提前接管诊断", "",
             "| 家族 | 续行方向 | 终局 | 物理步 | 最近目标距离 m | 最近点目标偏角 |",
             "|---|---|---|---:|---:|---:|"]
    for row in result["families"]:
        point = row["progress"]["closest"]
        lines.append(f"| {names[row['key']]} | {row['donor']} → {row['switch_to']} | "
                     f"{outcomes[row['continued_outcome']]} | {row['physics']:,} | "
                     f"{point['distance_m']:.8f} | {point['bearing_deg']:.3f}° |")
    lines += ["", f"两根第 100 步的完整积分摘要和 968 字节共同查询均已独审。共 "
              f"{result['native_physics_steps']:,} 物理步，无学习更新。"
              "仅作固定时点诊断，八持有资格新增 0。 [执行](EXECUTION.json)"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    mode, = sys.argv[1:]
    engine = native.south.endpoints.pair
    with patch.object(cycle, "READBACK", pair.volume.ENTRY), patch.multiple(engine, DOC=DOC, RUN=RUN):
        if mode == "register":
            register()
        elif mode == "close":
            cycle.close(DOC, RUN, ENTRY, findings)
        elif mode == "recover_backup":
            cycle.archive(DOC, RUN, ENTRY, recovery=True)
        else:
            cycle.run_worker(DOC, RUN, ENTRY, mode, solve, supervise=engine.supervise)
