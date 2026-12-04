"""Zero-physics preflight for native consequence replay."""
from pathlib import Path
import copy
import hashlib
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / "stage/docs/day_20261204/retention_memory_clive_20261204"
OUT = ROOT / "stage/runs/retention_memory_clive_preflight_20261204"
sys.path.insert(0, str(ROOT / "stage/experiments/retention_memory"))
import retention_memory_trial_20261204_corrected as R
import retention_memory_factorial_preflight_20261204 as F
import retention_memory_cstar_preflight_20261204 as C

ARMS = ("G", "C_offline", "C_live")
FORBIDDEN = {"dev_task6_00", "dev_task6_23"}


def save(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def source_records(logic):
    rows = []
    for path, task in C.SEEDS[1]:
        row = R.rec(logic, path, task)
        row["consequence"] = 1.0 if task == "dev_task6_04" else 0.75
        rows.append(row)
    return rows


def live_update(logic, rows, risks):
    _, actor, value, adam, value_adam = R.chain(logic)
    before = copy.deepcopy(actor)
    groups = R.groups(logic, actor, value, rows, [-1.0, -1.0])
    params = R.L.M.L.variables(actor)
    ppo = R.L.torch.zeros((), dtype=R.L.torch.float64)
    conflicts = []
    for f, raw, old, target, adv in groups:
        ratio = (R.L.density(R.L.M.location(actor, f), raw) - old).exp()
        ppo = ppo - R.L.torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).sum() / 512
    for f, raw, old, target, adv in groups:
        replay = (R.L.M.location(actor, f).clamp(-1, 1) - target.unsqueeze(-1)).square().mean() / 0.2 ** 2
        gp = R.L.torch.cat([x.flatten() for x in R.L.torch.autograd.grad(ppo, params, retain_graph=True)])
        gr = R.L.torch.cat([x.flatten() for x in R.L.torch.autograd.grad(replay, params, retain_graph=True)])
        conflicts.append(float(0.5 * (1.0 - (gp * gr).sum() / (gp.norm() * gr.norm() + 1e-30))))
    weights = [1.0 + float(risk) + 2.0 * conflict for risk, conflict in zip(risks, conflicts, strict=True)]
    for _ in range(4):
        groups, step_conflicts = C.groups_and_conflicts(logic, actor, value, rows)
        weights = [1.0 + float(risk) + 2.0 * conflict for risk, conflict in zip(risks, step_conflicts, strict=True)]
        adam.zero_grad(set_to_none=True); terms=[]; replay=[]
        for f, raw, old, target, adv in groups:
            ratio=(R.L.density(R.L.M.location(actor,f),raw)-old).exp()
            terms.append(-R.L.torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).sum()/512)
            replay.append((R.L.M.location(actor,f).clamp(-1,1)-target.unsqueeze(-1)).square().mean()/.2**2)
        loss=R.L.torch.stack(terms).mean()+10.0*(weights[0]*replay[0]+weights[1]*replay[1])/sum(weights)
        loss.backward(); R.L.torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True); adam.step()
    return before, actor, {"risks": list(risks), "conflicts": conflicts, "weights": weights}


def main():
    logic = R.B.R.load_logic(); rows = source_records(logic)
    _, base, _, _, _ = R.chain(logic)
    g, gw, gc, *_ = F.update(logic, "G", rows)
    before_off, off, ow, oc, dyn, inter, bp = C.cstar_update(logic, rows)
    before_live, live, live_meta = live_update(logic, rows, [1.0, 0.75])
    hashes = {"G": g.phash(), "C_offline": off.phash(), "C_live": live.phash()}
    assert hashes["C_live"] != hashes["G"] and hashes["C_live"] != hashes["C_offline"]
    assert hashes["C_offline"] != hashes["G"]
    assert all(row["task"] not in FORBIDDEN for row in rows)
    out = {"state":"PASS_ZERO_PHYSICS_CLIVE_RUNNER","native_physics_steps":0,
           "native_simulator_started":False,"arms":list(ARMS),"seed":1,
           "policy_hashes":hashes,"G_weights":gw,"C_offline_weights":ow,
           "C_offline_dynamic":dyn,"C_live":live_meta,
           "live_inputs":"synthetic terminal labels only for preflight, no archived consequence fields",
           "heldout_used_for_training":False,"forbidden_tasks_accessed":[],
           "budget":{"records":11,"physics_cap":360000,"commands_cap":14,"science_seconds":600,
                     "audit_seconds":90,"backup_seconds":180,"output_mib":10,"admission_mib":14}}
    save(DOC/'PREFLIGHT.json',out); save(OUT/'PREFLIGHT.json',out)
    print(json.dumps({"state":out["state"],"native_physics_steps":0,"policy_hashes":hashes}))


if __name__ == '__main__': main()
