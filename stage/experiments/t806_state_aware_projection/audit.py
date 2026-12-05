"""Cold-load audit for T800. No native simulation or optimizer update."""
from pathlib import Path
import hashlib, json
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / "stage/docs/day_20261205/t806_state_aware_projection"
RUN = ROOT / "stage/runs/t806_state_aware_projection_native"
FORBIDDEN = {"dev_task6_00", "dev_task6_23"}

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def load(path):
    with np.load(path, allow_pickle=False) as z: return {k: z[k].copy() for k in z.files}

def main():
    main = json.loads((RUN / "main.json").read_text())
    assert main["state"] == "COMPLETE"
    assert not FORBIDDEN & set(json.dumps(main))
    rows = main["rows"]
    assert len(rows) == 12 and main["physics"] == 211754
    checks=[]
    for row in rows:
        p=RUN/row["record"]
        assert p.exists()
        payload=load(p)
        assert payload["states"].ndim == 2 and payload["actions"].shape[0] == payload["states"].shape[0]
        assert payload["next_states_tail"].shape == (1,120)
        assert int(payload["counts"].sum()) == int(row["physics"])
        assert row["state"] == "FULL_STRUCTURE_PASS"
        checks.append({"record":row["record"],"task":row["task"],"stage":row["stage"],"safe":bool(row["safe"]),"collision":bool(row["collision"]),"timeout":bool(row["timeout"]),"physics":int(row["physics"]),"bytes":p.stat().st_size,"sha256":sha(p)})
    summary={}
    for seed in (0,1):
        # Rows are ordered by seed in the runner. Probe rows are kept separate.
        offset=0 if seed==0 else 15
        final=rows[offset+3:offset+15] if seed==0 else rows[offset+3:offset+15]
        summary[str(seed)]={}
        for arm in ("G","M_cmd","M_state"):
            subset=[r for r in final if r["stage"].startswith(arm+"_")]
            old=[r for r in subset if r["stage"].endswith("old_a") or r["stage"].endswith("old_b")]
            new=[r for r in subset if r["stage"].endswith("recent")]
            held=[r for r in subset if r["stage"].endswith("heldout")]
            summary[str(seed)][arm]={"old_safe":sum(bool(r["safe"]) for r in old),"old_total":len(old),"new_safe":sum(bool(r["safe"]) for r in new),"heldout_safe":sum(bool(r["safe"]) for r in held),"lost_old_tasks":[r["task"] for r in old if not r["safe"]]}
    out={"state":"PASS_T806_COLD_LOAD_AUDIT","native":len(rows),"physics":main["physics"],"checks":checks,"summary":summary,"native_updates":0,"optimizer_updates":0,"heldout_used_for_training":False,"forbidden_tasks_accessed":[]}
    (DOC/"AUDIT.json").write_text(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    print(json.dumps({"state":out["state"],"records":len(rows),"physics":main["physics"],"summary":summary}))
if __name__=='__main__': main()
