"""Independent label readout for the sealed T1229 paired capture."""
from collections import Counter
import gzip
import json
import os
from pathlib import Path

from t1095_gate_v2 import label
from t1178_control import D, R, S, locked, put, rel, sha

OUT = R / "t1229_paired_stress_risk"
CAP = OUT / "capture"
SPLITS = json.loads((OUT / "PAIR_INDEX.json").read_text())["splits"]


def read_member(folder):
    decisions = [json.loads(x) for x in (folder / "decisions.jsonl").read_text().splitlines()]
    ticks = [json.loads(x) for x in gzip.open(folder / "ticks.jsonl.gz", "rt")]
    rows = [x for x in decisions if x.get("k") == 5]
    assert len(rows) == 1 and rows[0]["prediction_only"] is True
    lab = label(ticks, 500, 300)
    return {
        "name": folder.name,
        "split": SPLITS[folder.name.rsplit("-", 1)[0]],
        "prediction_hash": rows[0]["observation_hash"],
        "action": rows[0]["command"]["a"],
        "label": lab,
        "ticks": len(ticks),
        "decision_sha": sha(folder / "decisions.jsonl"),
        "ticks_sha": sha(folder / "ticks.jsonl.gz"),
    }


def score_cold(names):
    return {n: read_member(CAP / n) for n in names}


def score_main(names):
    out = {}
    for n in names:
        folder = CAP / n
        decisions = [json.loads(x) for x in (folder / "decisions.jsonl").read_text().splitlines()]
        ticks = [json.loads(x) for x in gzip.open(folder / "ticks.jsonl.gz", "rt")]
        row = next(x for x in decisions if x.get("k") == 5)
        lab = label(ticks, 500, 300)
        out[n] = {"name": n, "split": SPLITS[n.rsplit("-", 1)[0]], "prediction_hash": row["observation_hash"],
                  "action": row["command"]["a"], "label": lab, "ticks": len(ticks),
                  "decision_sha": sha(folder / "decisions.jsonl"), "ticks_sha": sha(folder / "ticks.jsonl.gz")}
    return out


def metrics(records):
    pairs = {}
    for n, r in records.items():
        fam = n.rsplit("-", 1)[0]
        pairs.setdefault(fam, {})[n.rsplit("-", 1)[1]] = r
    out = {"members": len(records), "pairs": len(pairs), "complete_members": 0, "events": 0,
           "censored_members": 0, "pair_complete": 0, "pair_event_discordant": 0,
           "pair_outcome_same": 0, "causes": Counter(), "splits": {}}
    for fam, pair in pairs.items():
        for r in pair.values():
            lab = r["label"]
            out["complete_members"] += int(bool(lab["full"]))
            out["events"] += int(lab["y"] == 1)
            out["censored_members"] += int(lab["y"] is None)
            if lab["cause"]:
                out["causes"][lab["cause"]] += 1
            split = r["split"]
            out["splits"].setdefault(split, {"members": 0, "complete": 0, "events": 0})
            out["splits"][split]["members"] += 1
            out["splits"][split]["complete"] += int(bool(lab["full"]))
            out["splits"][split]["events"] += int(lab["y"] == 1)
        if len(pair) == 2 and all(x["label"]["full"] for x in pair.values()):
            out["pair_complete"] += 1
            ys = [pair[k]["label"]["y"] for k in ("base", "shift")]
            out["pair_event_discordant"] += int(ys[0] != ys[1])
            out["pair_outcome_same"] += int(ys[0] == ys[1])
    out["causes"] = dict(out["causes"])
    out["formal_event_minimum_pass"] = out["events"] >= 20
    out["paired_comparison_estimable"] = out["pair_event_discordant"] > 0
    out["formal_risk_gate"] = bool(out["formal_event_minimum_pass"] and out["paired_comparison_estimable"])
    return out


def main():
    with locked():
        seal = json.loads((OUT / "PREDICTIONS_SEALED.json").read_text())
        assert seal["labels_read"] is False and seal["count"] == 96
        names = sorted(p.name for p in CAP.iterdir() if p.is_dir() and p.name.startswith("T1229-F"))
        assert len(names) == 96
        cold = score_cold(names)
        main = score_main(names)
        assert cold == main
        result = metrics(cold)
        result.update(task="T1229", labels_read=True, prediction_seal=sha(OUT / "PREDICTIONS_SEALED.json"),
                      cold_main_equal=True, actor_updates=0, critic_updates=0, optimizer_steps=0,
                      training_authorized=False, q_gate="UNCHANGED_NO_READOUT", support_gate="UNCHANGED_NO_READOUT")
        put(OUT / "COLD_LABELS.json", cold)
        put(OUT / "MAIN_LABELS.json", main)
        put(OUT / "LABEL_SCORE.json", result)
        report = "# T1229 配对标签独审\n\n" + json.dumps(result, ensure_ascii=False, indent=2) + "\n"
        put(OUT / "LABEL_REPORT.md", report)
        print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
