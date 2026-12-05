"""T815 zero-physics parallel command/state/outcome acceptance."""
from pathlib import Path
import copy
import json
import importlib.util
import hashlib

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / "stage/docs/day_20261205/t815_parallel_acceptance"
OUT = ROOT / "stage/runs/t815_parallel_acceptance"
spec = importlib.util.spec_from_file_location("t810", ROOT / "stage/experiments/t810_q1_preflight/preflight.py")
P = importlib.util.module_from_spec(spec); spec.loader.exec_module(P)
R = P.R

ARMS = ("U", "M_cmd", "M_state", "C_parallel")
SEEDS = (0, 1)
OUTCOME_THRESHOLD = 1e-3


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""): h.update(block)
    return h.hexdigest()


def save(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def outcome_score(logic, actor, before, source):
    scores = []
    for record, severity in zip(source, (2.5, 1.5), strict=True):
        delta = float((P.command(logic, actor, record) - P.command(logic, before, record)).abs().max())
        scores.append(delta * (1.0 + severity))
    return max(scores), scores


def interpolate(destination, before, after, alpha):
    with R.L.torch.no_grad():
        for current, old, new in zip(destination.parameters(), before.parameters(), after.parameters(), strict=True):
            current.copy_(old + alpha * (new - old))


def combined_project(logic, actor, before, protected, source, include_outcome):
    def measure(candidate):
        local, hidden, closed = P.measure(logic, candidate, before, protected)
        outcome, outcome_values = outcome_score(logic, candidate, before, source)
        return local, hidden, closed, outcome, outcome_values

    initial = measure(actor)
    state_aware = True
    valid = initial[0] <= P.CMD_MARGIN and initial[1] <= P.HIDDEN_MARGIN and initial[2] <= P.CMD_MARGIN and (not include_outcome or initial[3] <= OUTCOME_THRESHOLD)
    if valid:
        return 1.0, *initial, False
    low, high = 0.0, 1.0
    for _ in range(40):
        alpha = (low + high) / 2.0
        candidate = copy.deepcopy(before); interpolate(candidate, before, actor, alpha)
        q = measure(candidate)
        ok = q[0] <= P.CMD_MARGIN and q[1] <= P.HIDDEN_MARGIN and q[2] <= P.CMD_MARGIN and (not include_outcome or q[3] <= OUTCOME_THRESHOLD)
        if ok: low = alpha
        else: high = alpha
    interpolate(actor, before, actor, low)
    final = measure(actor)
    outcome_active = include_outcome and initial[3] > OUTCOME_THRESHOLD and final[3] <= OUTCOME_THRESHOLD
    return low, *final, outcome_active


def run_seed(logic, seed):
    source = P.source_records(logic, seed); protected = P.retained_records(logic, seed); results = {}
    for arm in ARMS:
        _, actor, value, adam, value_adam = R.chain(logic); baseline = copy.deepcopy(actor); rows=[]
        for batch in range(6):
            before=copy.deepcopy(actor); P.update(logic,actor,value,adam,value_adam,source,"G")
            if arm=="U":
                local,hidden,closed=P.measure(logic,actor,before,protected); outcome,vals=outcome_score(logic,actor,before,source); alpha=1.0; active=False
            else:
                alpha,local,hidden,closed,outcome,vals,active=combined_project(logic,actor,before,protected,source,arm=="C_parallel")
            rows.append({"batch":batch,"alpha":alpha,"local_command_delta":local,"hidden_delta":hidden,"closed_loop_command_delta":closed,"outcome_score":outcome,"outcome_scores":vals,"outcome_active":active,"parameter_delta_l2":float((P.vector(actor)-P.vector(baseline)).norm())})
        results[arm]={"policy_sha256":actor.phash(),"rows":rows}
    return results


def main():
    logic=P.R.B.R.load_logic(); out={"state":"PASS_ZERO_PHYSICS_T815","native_physics_steps":0,"native_started":False,"outcome_threshold":OUTCOME_THRESHOLD,"arms":{},"seeds":list(SEEDS),"heldout_used_for_training":False,"forbidden_tasks_accessed":[]}
    for seed in SEEDS: out["arms"][f"seed{seed}"]=run_seed(logic,seed)
    active=0
    for seed in SEEDS:
        data=out["arms"][f"seed{seed}"]
        if len({data[a]["policy_sha256"] for a in ARMS}) != len(ARMS): out["state"]="FAIL_DISTINCT_HASHES"
        for arm in ARMS:
            if not all(r["parameter_delta_l2"]>1e-8 for r in data[arm]["rows"]): out["state"]="FAIL_NONZERO_UPDATE"
        active += sum(r["outcome_active"] for r in data["C_parallel"]["rows"])
        if sum(r["alpha"]>0.05 for r in data["C_parallel"]["rows"])<2: out["state"]="FAIL_PARALLEL_GATE_FROZEN"
    if active==0: out["state"]="FAIL_OUTCOME_CONSTRAINT_INACTIVE"
    save(DOC/"PREFLIGHT.json",out); save(OUT/"PREFLIGHT.json",out); print(json.dumps({"state":out["state"],"native_physics_steps":0,"outcome_active_batches":active}))


if __name__=="__main__": main()
