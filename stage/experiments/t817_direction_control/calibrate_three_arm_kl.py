"""Measure a prospective KL limit on one frozen development history."""

import json
import time

import numpy as np

from g_seed0_pressure import PRIOR, SOURCE, check_resources, modules
from new_skill_pair_panel import CHECKPOINT_DOC, CHECKPOINT_RUN


SIGMA = 0.05
COMMAND_LIMIT = 0.0002


def means(learner, actor, observations):
    torch = learner.torch
    hidden, rows = None, []
    with torch.no_grad():
        for observation in torch.from_numpy(observations):
            normalized = actor.normalized(observation[None])
            encoded, hidden = actor.core(actor.encoder(normalized)[None], hidden)
            rows.append(actor.location(encoded[0], normalized)[0])
    return torch.stack(rows).numpy()


def measure(reference, candidate):
    delta = candidate-reference
    kl = np.square(delta).sum(axis=1)/(2*SIGMA**2)
    a = reference.clip(-1., 1.).astype(np.float32).astype(np.float64)
    b = candidate.clip(-1., 1.).astype(np.float32).astype(np.float64)
    return dict(kl_mean=float(kl.mean()), kl_peak=float(kl.max()),
                max_executed_delta=float(np.abs(b-a).max()),
                max_latent_mean_delta=float(np.abs(delta).max()))


def main():
    start = time.monotonic()
    while time.monotonic()-start < 30:
        check_resources()
        time.sleep(0.5)
    panel, logic, _, _ = modules()
    p, learner = panel.P, logic.L
    torch = learner.torch

    def no_native_or_update(*_args, **_kwargs):
        raise RuntimeError("Calibration is read-only on saved observation histories")

    torch.Tensor.backward = torch.autograd.grad = torch.optim.Adam.step = no_native_or_update
    logic.Native.start = logic.Native.collect = no_native_or_update
    saved = p.read(SOURCE/"main.json")
    checkpoint = p.read(CHECKPOINT_RUN/"main_result.json")
    assert p.read(CHECKPOINT_RUN/"PROGRESS.json")["state"] == "INDEPENDENT_AUDIT_PASS"
    assert p.read(CHECKPOINT_DOC/"BACKUP_READBACK_RECEIPT.json")["state"] == "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"
    hold = p.read(PRIOR/"main_result.json")["rows"][3]
    assert hold["task"] == "hold_task6_06" and hold["safe"]
    trace_path = p.checked(dict(path=str(PRIOR/"episode_03.npz"), sha256=hold["raw_sha256"]))
    trace = panel.restore_record(logic, logic.load(trace_path))
    assert trace["seed"].tolist() == [-1, -1]
    assert trace["sigma"].tolist() == [SIGMA, SIGMA]
    assert len(trace["states"]) == 207

    def evaluate(file, expected_policy):
        actor = learner.make_actor()
        parameters = np.load(file, allow_pickle=False)
        assert parameters.shape == (11906,)
        panel.margin.copy_vector(torch, learner.M.L.variables(actor), torch.from_numpy(parameters))
        assert actor.phash() == expected_policy
        check_resources()
        return means(learner, actor, trace["states"])

    source = SOURCE/"rescue_parameters.npy"
    assert p.sha(np.load(source, allow_pickle=False).tobytes()) == saved["rescue_parameters_sha256"]
    parent = evaluate(source, saved["rescue"]["policy_sha256"])
    assert np.array_equal(parent, trace["locations"])
    assert np.array_equal(parent.clip(-1, 1).astype(np.float32), trace["actions"])
    results = {}
    for arm in ("U", "command_only"):
        file = p.checked(dict(path=str(CHECKPOINT_RUN/f"{arm}.npy"),
                              sha256=checkpoint["parameter_files_sha256"][arm]))
        candidate = evaluate(file, checkpoint["final_policy_sha256"][arm])
        results[arm] = dict(policy_sha256=checkpoint["final_policy_sha256"][arm],
                            vector_sha256=checkpoint["parameter_files_sha256"][arm],
                            **measure(parent, candidate))
    limit = results["command_only"]["kl_mean"]
    assert 0 < limit and results["command_only"]["max_executed_delta"] <= COMMAND_LIMIT
    assert results["U"]["max_executed_delta"] > COMMAND_LIMIT
    fixed = np.zeros_like(parent)
    spike = fixed.copy()
    spike[0, 0] = 2*COMMAND_LIMIT
    clipped = np.full_like(parent, 1.001)
    clipped_shift = np.full_like(parent, 1.002)
    cases = {"single_row_spike": measure(fixed, spike), "saturated_distributions": measure(clipped, clipped_shift)}
    check_resources()
    result = dict(state="ARCHIVED_CALIBRATION_ONLY", calibration_rule="mean KL of archived command-only actor",
                  history_task=hold["task"], history_rows=len(trace["states"]), history_sha256=hold["raw_sha256"],
                  reference_policy_sha256=saved["rescue"]["policy_sha256"], sigma=SIGMA,
                  command_limit=COMMAND_LIMIT, command_projection_radius=saved["maximum_added_parameter_norm"],
                  proposed_mean_kl_limit=limit, archived_actors=results, synthetic_examples=cases,
                  forward_decisions=3*len(trace["states"]), native_steps=0, optimizer_steps=0)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
