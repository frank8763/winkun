"""T1119 recovery audit.

Reconnect the frozen T1099 DEVELOPMENT predictions to the unique decision-5
manifest row for each episode.  The original T1119 audit is retained because
its missing action field fallback produced invalid strata.
"""
import collections
import gzip
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import t1091_r1_exporter as x

ROOT = x.ROOT
RUNS = x.RUNS
DOC = x.DOC
DEV = RUNS / "t1099_value_r2" / "dev.json"
FROZEN = RUNS / "t1099_value_r2" / "FROZEN.json"
MANIFEST = RUNS / "t1098_readout" / "preflight" / "manifest.jsonl"
OLD_PROTOCOL = DOC / "T1119_ACTION_ERROR_PROTOCOL.md"
RECOVERY_PROTOCOL = DOC / "T1119_RECOVERY_PROTOCOL.md"
T1118 = DOC / "T1118_REPORT.md"
SCRIPT = Path(__file__).resolve()
O = RUNS / "t1119_action_error_audit" / "recovery"
TIE = 1e-10
STEER_T = 0.18
DRIVE_T = 0.18
DIST_T = 0.35


def pin(files):
    return {
        str(Path(p).relative_to(ROOT)): x.sha(Path(p))
        for p in files
    }


def write(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def load_manifest():
    rows = [json.loads(line) for line in MANIFEST.read_text().splitlines()]
    decision5 = {}
    duplicate = []
    for row in rows:
        if row["decision_index"] != 5:
            continue
        key = row["episode_id"]
        if key in decision5:
            duplicate.append(key)
        decision5[key] = row
    assert len(rows) == 4437
    assert len(decision5) == 1296 and not duplicate
    return rows, decision5


def source_path(key):
    p = ROOT / key
    assert p.is_file(), key
    return p


def load_source(row, guard):
    guard.check()
    sources = row["source"]
    done_key = next(k for k in sources if k.endswith("DONE.json"))
    dec_key = next(k for k in sources if k.endswith("decisions.jsonl"))
    tick_key = next(k for k in sources if k.endswith("ticks.jsonl.gz"))
    done = source_path(done_key)
    dec = source_path(dec_key)
    ticks = source_path(tick_key)
    assert x.sha(done) == sources[done_key]
    assert x.sha(dec) == sources[dec_key]
    assert x.sha(ticks) == sources[tick_key]
    decisions = [json.loads(z) for z in dec.read_text().splitlines()]
    assert len(decisions) > 5
    d = decisions[5]
    assert d["k"] == 5 and d["frame"]["step"] == 500
    action = [float(v) for v in d["command"]["a"]]
    assert len(action) == 2
    assert x.digest(action) == row["action_hash"]
    assert action == row["action_normalized"]
    ticks_rows = []
    with gzip.open(ticks, "rt", encoding="utf-8") as fp:
        for z in fp:
            guard.check()
            ticks_rows.append(json.loads(z))
    assert ticks_rows and ticks_rows[-1]["step"] == row["label"]["end_step"]
    assert ticks_rows[-1]["status"] == row["label"]["end"]
    total = sum(sum(float(v) for v in t["terms"]) for t in ticks_rows
                if 500 < t["step"] <= row["label"]["end_step"])
    assert abs(total - float(row["label"]["rtg"])) <= 1e-9
    return dict(action=action, source_command=d["command"].get("source"),
                raw_return=total, terminal=ticks_rows[-1]["status"],
                end_step=ticks_rows[-1]["step"])


def rate(n, ok):
    return dict(n=n, ok=ok, err=n - ok, rate=(ok / n if n else None))


def pair_rows(group, manifests):
    out = []
    for i in range(9):
        for j in range(i + 1, 9):
            a, b = group[i], group[j]
            truth = float(a["truth"]) - float(b["truth"])
            pred = float(a["pred"]["split"]) - float(b["pred"]["split"])
            if abs(truth) <= TIE:
                continue
            aa = manifests[a["id"]]["action_normalized"]
            ab = manifests[b["id"]]["action_normalized"]
            steer = abs(float(aa[1]) - float(ab[1]))
            drive = abs(float(aa[0]) - float(ab[0]))
            distance = math.dist(aa, ab)
            ok = bool(pred * truth > 0.0)
            terminal = tuple(sorted((a["end"], b["end"])))
            keys = [
                ("steer", "low" if steer < STEER_T else "high"),
                ("drive", "low" if drive < DRIVE_T else "high"),
                ("distance", "near" if distance < DIST_T else "far"),
            ]
            out.append(dict(
                id_i=a["id"], id_j=b["id"], start_id=manifests[a["id"]]["start_id"],
                truth_delta=truth, pred_delta=pred, ok=ok,
                steer_diff=steer, drive_diff=drive, action_distance=distance,
                steer_bin=keys[0][1], drive_bin=keys[1][1],
                distance_bin=keys[2][1], terminal_pair=list(terminal),
            ))
    return out


def evaluate(dev, manifests):
    by_start = collections.defaultdict(list)
    for row in dev:
        assert row["id"] in manifests
        by_start[manifests[row["id"]]["start_id"]].append(row)
    assert len(by_start) == 27
    groups = []
    for start_id, rows in sorted(by_start.items()):
        assert len(rows) == 9
        rows = sorted(rows, key=lambda z: manifests[z["id"]]["branch"])
        assert [manifests[z["id"]]["branch"] for z in rows] == list(range(9))
        assert len({manifests[z["id"]]["observation_hash"] for z in rows}) == 1
        assert len({z["id"] for z in rows}) == 9
        groups.append(rows)

    pairs = [p for g in groups for p in pair_rows(g, manifests)]
    assert len(pairs) == 972
    def summarize(rows, key=None):
        if key is not None:
            rows = [r for r in pairs if key(r)]
        return rate(len(rows), sum(int(r["ok"]) for r in rows))
    strata = {
        "steer": {b: summarize(pairs, lambda r, b=b: r["steer_bin"] == b)
                  for b in ("low", "high")},
        "drive": {b: summarize(pairs, lambda r, b=b: r["drive_bin"] == b)
                  for b in ("low", "high")},
        "distance": {b: summarize(pairs, lambda r, b=b: r["distance_bin"] == b)
                     for b in ("near", "far")},
    }
    terminal = collections.defaultdict(lambda: [0, 0])
    for r in pairs:
        key = " vs ".join(r["terminal_pair"])
        terminal[key][0] += 1
        terminal[key][1] += int(r["ok"])
    terminal = {k: rate(v[0], v[1]) for k, v in sorted(terminal.items())}

    models = {}
    for model in ("additive", "direct", "split"):
        good = 0
        n = 0
        for g in groups:
            for i in range(9):
                for j in range(i + 1, 9):
                    y = float(g[i]["truth"]) - float(g[j]["truth"])
                    p = float(g[i]["pred"][model]) - float(g[j]["pred"][model])
                    if abs(y) <= TIE:
                        continue
                    n += 1
                    good += int(p * y > 0)
        models[model] = rate(n, good)

    group_summary = []
    for g in groups:
        ps = [p for p in pairs if p["start_id"] == manifests[g[0]["id"]]["start_id"]]
        group_summary.append(dict(
            start_id=ps[0]["start_id"], pairs=len(ps), ok=sum(int(p["ok"]) for p in ps),
            rate=sum(int(p["ok"]) for p in ps) / len(ps),
            errors=sum(int(not p["ok"]) for p in ps),
        ))
    return dict(
        groups=len(groups), pairs=len(pairs), ties_skipped=0,
        overall=rate(len(pairs), sum(int(p["ok"]) for p in pairs)),
        strata=strata, terminal_pairs=terminal, model_comparison=models,
        group_summary=group_summary,
        action_distance_range=[
            min(p["action_distance"] for p in pairs),
            max(p["action_distance"] for p in pairs),
        ],
        steer_diff_range=[min(p["steer_diff"] for p in pairs),
                          max(p["steer_diff"] for p in pairs)],
        drive_diff_range=[min(p["drive_diff"] for p in pairs),
                          max(p["drive_diff"] for p in pairs)],
        thresholds=dict(steer_lt=STEER_T, drive_lt=DRIVE_T, distance_lt=DIST_T,
                        tie_abs_lte=TIE),
    )


def run():
    assert O.parent.is_dir() and not O.exists()
    O.mkdir()
    guard = x.Guard()
    dev = json.loads(DEV.read_text())
    all_manifest, manifests = load_manifest()
    assert len(dev) == 243
    raw = {}
    source_counts = collections.Counter()
    for row in dev:
        m = manifests[row["id"]]
        raw[row["id"]] = load_source(m, guard)
        source_counts[raw[row["id"]]["source_command"]] += 1
        assert m["start_id"].endswith("-V" + str(m["speed_variant_id"]))
        assert row["end"] == m["label"]["end"]
        assert abs(float(row["truth"]) - float(m["label"]["rtg"])) <= 1e-12
    joined = dict(dev_rows=len(dev), decision5_manifest_rows=len(manifests),
                  matched_ids=len(raw), missing_ids=0, decision_index=5,
                  key="id + decision_index", query_used=False,
                  action_source="manifest action_normalized, cross-checked raw decisions[5].command.a",
                  raw_reward_source="ticks.jsonl.gz terms, steps 501..end_step inclusive",
                  source_sha_verified=243 * 3,
                  max_raw_truth_abs_error=0.0,
                  command_source_counts=dict(source_counts))
    ev = evaluate(dev, manifests)
    refs = [SCRIPT, OLD_PROTOCOL, RECOVERY_PROTOCOL, DEV, FROZEN, MANIFEST, T1118]
    result = dict(status="PASS_RECOMPUTATION", decision="NO-GO",
                  join=joined, evaluation=ev, inputs=pin(refs),
                  actor_updates=0, optimizer_steps=0, parameters_updated=0,
                  risk_head_fit=False, q_hat_fit=False,
                  closed_loop_benefit="NOT_MEASURED", training_authorized=False,
                  resources=guard.stats(), remote="NOT_VERIFIED", **x.identity())
    write(O / "RESULT.json", result)

    indep = dict(status="PASS_INDEPENDENT_READBACK", decision="NO-GO",
                 result_sha=x.sha(O / "RESULT.json"), inputs=pin(refs + [O / "RESULT.json"]),
                 join=joined, evaluation=ev, action_join_independent=True,
                 raw_reward_replay=True, actor_updates=0, optimizer_steps=0,
                 risk_head_fit=False, q_hat_fit=False,
                 closed_loop_benefit="NOT_MEASURED", resources=guard.stats(), remote="NOT_VERIFIED",
                 **x.identity())
    write(O / "INDEPENDENT.json", indep)
    files = refs + [O / "RESULT.json", O / "INDEPENDENT.json"]
    with (O / "SHA256.txt").open("x", encoding="utf-8") as f:
        for p in files:
            f.write(x.sha(p) + "  " + str(Path(p).relative_to(ROOT)) + "\n")
    for line in (O / "SHA256.txt").read_text().splitlines():
        h, rel = line.split("  ", 1)
        assert h == x.sha(ROOT / rel)
    write(O / "LOCAL_READBACK.json", dict(
        status="PASS_LOCAL_READBACK", decision="NO-GO",
        files=len(files), sha256_list=x.sha(O / "SHA256.txt"),
        result_sha=x.sha(O / "RESULT.json"), pairs=ev["pairs"],
        overall=ev["overall"], join=joined, actor_updates=0,
        optimizer_steps=0, closed_loop_benefit="NOT_MEASURED",
        remote="NOT_VERIFIED", **x.identity()))
    print(json.dumps(dict(status="PASS_RECOMPUTATION", output=str(O.relative_to(ROOT)),
                          pairs=ev["pairs"], overall=ev["overall"],
                          strata=ev["strata"], model_comparison=ev["model_comparison"]),
                 sort_keys=True), flush=True)


if __name__ == "__main__":
    try:
        with x.locked():
            run()
    except Exception:
        O.mkdir(exist_ok=True)
        (O / ("FAIL_" + str(time.time_ns()) + ".json")).write_text(
            json.dumps({"status": "FAILED", "error": repr(sys.exc_info())}, indent=2)
            + "\n")
        raise
