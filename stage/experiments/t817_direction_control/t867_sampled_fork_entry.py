"""Verify the frozen seeded fork at the simulator boundary, with zero physics."""

import argparse
import inspect
import json
from pathlib import Path
import time
from types import SimpleNamespace

import t866_wide_matched_sampling_support as source
from three_arm_backup import RECEIPT_STATE, sync


DOC = source.DOC.with_name("t867_sampled_fork_entry")
RUN = source.RUN.with_name("t867_sampled_fork_entry")
supervisor = source.supervisor
wide = source.wide


class CapturedCommand(Exception):
    pass


def probe(step, logic, actor, record, cut, seed, command):
    np, torch = logic.np, logic.L.torch
    actor.reset_noise()
    actor.sample = True
    actor.rng = np.random.default_rng(seed)
    hidden = None
    with torch.no_grad():
        for observation in record["states"][:cut]:
            _, _, hidden, _ = actor.step(torch.from_numpy(observation[None]), hidden)
    assert logic.same(hidden[0, 0].numpy(), record["hidden_before"][cut])
    received = []

    def capture(_env, action):
        received.append(action.copy())
        raise CapturedCommand

    observation = record["states"][cut]
    pose = record["poses"][cut]
    history = tuple(record[key][cut] for key in ("history_poses", "history_goals", "history_times"))
    goal = record["goal"]
    env = SimpleNamespace(_pose=lambda: pose, _goal_state=lambda: (None, float(np.linalg.norm(goal-pose[:2]))))
    session = SimpleNamespace(env=env, w=SimpleNamespace(get=lambda _env: history), q=actor, hidden=hidden,
                              guard=lambda **_: None, cap=int(record["step_cap"]),
                              steps=int(record["native_counts"][:cut].sum()), goal=goal, done=lambda: False,
                              packet=lambda: observation, native=SimpleNamespace(step_checked=capture))
    try:
        step(session, forced=command, owner=1)
    except CapturedCommand:
        pass
    assert len(received) == 1 and logic.same(received[0], command)
    assert len(actor.tape) == cut+1
    assert logic.same(actor.tape[-1]["innovations"], record["innovations"][cut])
    assert logic.same(actor.tape[-1]["raw_actions"], record["raw_actions"][cut])
    assert logic.same(session.hidden[0, 0].numpy(), record["hidden_before"][cut+1])
    assert logic.same(actor.rng.normal(size=2), record["innovations"][cut+1])
    return dict(command=command.tolist(), proposal_innovation=record["innovations"][cut].tolist(),
                next_innovation=record["innovations"][cut+1].tolist())


def solve(auth, audit):
    isolated = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s"] if audit else auth["main_limit_s"]
    deadline = min(auth["stop_epoch"], time.time()+limit)

    def forbid(*_args, **_kwargs):
        raise RuntimeError("Fork entry preflight forbids native interactions and gradients")

    assert sync.read(source.DOC/"EXECUTION.json")["audit_pass"]
    assert sync.read(source.DOC/"REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    parent = sync.read(source.RUN/"main_result.json")
    assert parent["qualified"] and [row["task"] for row in parent["rows"]] == list(source.TASKS)
    panel, logic, _, _ = wide.prior.study.modules()
    import t665_native
    np, torch = logic.np, logic.L.torch
    logic.Native.start = logic.Native.collect = forbid
    torch.autograd.grad = torch.Tensor.backward = torch.optim.Adam.step = forbid
    step = t665_native.Base.Session.step
    assert str(Path(inspect.getsourcefile(step)).relative_to(wide.ROOT)) == auth["step_source"]
    actor, _ = wide.prior.load_actor(logic.L, wide.prior.PARENT, auth["t786"])
    actor.requires_grad_(False)
    contract = sync.read(source.RUN/"INPUT_CONTRACT.json")
    results = []
    for index, row in enumerate(parent["rows"]):
        wide.prior.guarded(deadline)
        task, seed = row["task"], row["seed"]
        path = source.RUN/f"episode_{index:02d}.npz"
        measured = panel.read_episode(logic, actor, path, task, contract["tasks"][task]["job"],
                                      record_slot=2**20, policy_seed=seed)
        assert measured == {key: row[key] for key in measured}
        record = logic.load(path)
        cut = (row["decisions"]-1)//2
        assert cut == auth["cut_decisions"][index]
        actual = record["actions"][cut]
        commands = [(actual.astype(np.float64)+[0., scale*auth["steer_delta"]]).clip(-1, 1).astype(np.float32)
                    for scale in (-1, 1)]
        deltas = [float(command[1])-float(actual[1]) for command in commands]
        qualified = all(command[0] == actual[0] and abs(delta-scale*auth["steer_delta"]) < 1e-6
                        for scale, command, delta in zip((-1, 1), commands, deltas, strict=True))
        probes = [probe(step, logic, actor, record, cut, seed, command) for command in commands] if qualified else []
        results.append(dict(task=task, seed=seed, cut=cut, original=actual.tolist(), commands=[c.tolist() for c in commands],
                            executed_steer_deltas=deltas, qualified=qualified, probes=probes))
    wide.prior.guarded(deadline)
    return dict(state="SAMPLED_FORK_INTERFACE_CHECKED", rows=results,
                qualified=all(row["qualified"] for row in results), native_physics_steps=0, optimizer_steps=0,
                duration_contract=dict(native=0, physics=0, commands=0, simulator_boundary_probes=sum(len(row["probes"]) for row in results)),
                elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=isolated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise", action="store_true")
    mode.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = sync.read(DOC/"AUTHORIZATION.json")
    if args.supervise:
        supervisor.DOC, supervisor.RUN, supervisor.ENTRY = DOC, RUN, Path(__file__).resolve()
        supervisor.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        supervisor.PAUSE_ON_OVERLAP = True
        supervisor.main()
    else:
        result = solve(auth, args.audit)
        role = "audit" if args.audit else "main"
        with (RUN/f"{role}_result.json").open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
