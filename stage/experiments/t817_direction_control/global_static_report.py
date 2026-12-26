"""Summarize the original Stage panel and verify local closeout originals."""

from collections import Counter, defaultdict
import sys

import numpy as np

import global_static_completion as blocks


ROOT, DOC, RUNS = blocks.ROOT, blocks.DOC, blocks.RUNS
RECOVERY = RUNS / "static_engineering_recovery"
DISTANCES = {"fullfield_1": "全场约 5.204 米", "fullfield_2": "全场约 9.617 米",
             "fullfield_3": "全场约 12.565 米"}
T502_REGISTRATION = ROOT / "stage/runs/t502_fullfield_probe/registered_protocol_before_geometry.json"
WIDE_SCOPE = ROOT / "stage/experiments/t665_remaining_verification/t665_learning.py"


def field_outcome(flags, positions, boundary):
    assert flags[-1].sum() == 1
    terminal = ("collision", "arrival", "timeout")[int(np.flatnonzero(flags[-1])[0])]
    maximum = float(np.abs(positions[:, :2]).max())
    return ("boundary" if maximum > boundary else terminal), maximum


def write_report():
    panel = blocks.read(blocks.ROSTER)
    attempts = blocks.consumed_attempts()
    audited = {}
    audits = [*RUNS.glob("global_static_*/AUDIT.json"), *RUNS.glob("global_static_*/CENSORED_AUDIT.json"),
              *RECOVERY.glob("global_static_*/AUDIT.json"), *RECOVERY.glob("global_static_*/CENSORED_AUDIT.json")]
    for audit in sorted(audits):
        progress = blocks.read(audit.with_name("PROGRESS.json"))
        finished = "COMPLETE" if audit.name == "AUDIT.json" else "INCOMPLETE"
        if progress["state"] != finished:
            continue
        data = blocks.read(audit)
        assert data["state"] == "AUDIT_PASS"
        for row in data["rows"]:
            if "outcome" in row:
                source = ROOT / row["source"]
                assert row["id"] not in audited
                assert blocks.sha(source) == row["sha256"]
                evidence = dict(row, audit=str(audit.relative_to(ROOT)))
                if audit.is_relative_to(RECOVERY):
                    original = attempts[row["id"]]
                    progress = blocks.read(original.with_name("PROGRESS.json"))
                    assert progress["state"] == "INCOMPLETE"
                    cfg = blocks.read(blocks.authorization(audit.parent.name.removeprefix("global_static_")))
                    prior = cfg["prior_interrupted"][row["id"]]
                    assert ROOT / prior["attempt"] == original
                    evidence.update(origin="engineering_recovery", prior_attempt=prior["attempt"],
                                    prior_charged_steps=prior["charged"])
                audited[row["id"]] = evidence
    stats = defaultdict(Counter)
    results = []
    field_limit = blocks.read(T502_REGISTRATION)["field_limit_m"]
    assert field_limit == 7.5
    for row in panel["tasks"]:
        name = row["id"]
        group = stats[row["cohort"]]
        group["total"] += 1
        baseline = row["T501"]
        if row["T786"]:
            candidate = dict(row["T786"], origin="historical")
        elif name in audited:
            candidate = {"origin": "new", **audited[name]}
        elif name in attempts:
            attempt = attempts[name]
            run_progress = blocks.read(attempt.parent / "PROGRESS.json")
            index = attempt.stem.split("_", 1)[1]
            ledger = attempt.with_name(f"STEPS_{index}.u8")
            candidate = dict(outcome="engineering_censored" if run_progress["state"] == "INCOMPLETE" else "pending_audit",
                             charged_steps=ledger.stat().st_size if ledger.exists() else 0,
                             attempt=str(attempt.relative_to(ROOT)))
        else:
            candidate = dict(outcome="unattempted")
        if original := row["original_global_reset"]:
            path = ROOT / original["record"]
            assert blocks.sha(path) == original["record_sha256"]
            with np.load(path, allow_pickle=False) as raw:
                positions = np.vstack((raw["poses"], raw["next_poses"][-1]))
                baseline, _ = field_outcome(raw["end_flags"], positions, field_limit)
            assert (baseline == "arrival") == (row["T501"] == "arrival")
            if "source" in candidate:
                path = ROOT / candidate["source"]
                assert blocks.sha(path) == candidate["sha256"]
                with np.load(path, allow_pickle=False) as raw:
                    positions = np.vstack((raw["poses"], raw["last_pose"]))
                    revised, maximum = field_outcome(raw["flags"], positions, field_limit)
                candidate.update(outcome=revised, audited_outcome_at_7m=candidate["outcome"],
                                 max_decision_abs_xy_m=maximum)
        elif "native_terminal" in candidate:
            # The original short-distance and wide-field acceptance uses the
            # native terminal. Only the full-field cohort applies a second
            # field-limit gate in the original comparator.
            candidate.update(outcome=candidate["native_terminal"], audited_outcome_at_7m=candidate["outcome"])
            if "reset" in candidate:
                goal = np.asarray(candidate["reset"]["goal_xy"])
                candidate["goal_distance_outside_7m_box_m"] = float(np.linalg.norm(goal - goal.clip(-7., 7.)))
        group["T501_arrival"] += baseline == "arrival"
        group[candidate["outcome"]] += 1
        group["historical"] += candidate.get("origin") == "historical"
        group["new"] += candidate.get("origin") == "new"
        group["engineering_recovery"] += candidate.get("origin") == "engineering_recovery"
        results.append(dict(id=name, cohort=row["cohort"], T501=baseline, T786=candidate))
    blocks.base.write(DOC / "STATIC_RESULTS.json", {
        "roster_sha256": blocks.sha(blocks.ROSTER), "model": panel["policy"],
        "ordered_results": results, "groups": stats, "T502_field_limit_m": field_limit,
        "T502_field_limit_source_sha256": blocks.sha(T502_REGISTRATION),
        "short_and_wide_original_acceptance_source_sha256": blocks.sha(WIDE_SCOPE),
    })
    lines = [
        "# Stage 固定静态面板结果",
        "",
        "冻结 T786 与归档 T501 使用同一份原 Stage 407 项清单。表中分母为固定任务数，"
        "待审和工程中断计入缺测。T786 仅计入历史匹配原档和新独立审计结果。",
        "原 3–8 米组按原生终局计分，T502 另按原登记的 7.5 米坐标界限和动作决策位姿计算。"
        "额外的 7 米判定保存在独审与逐条记录。宽场 8 米右向固定目标 x=8.179 米，"
        "其 0.20 米到达区与额外 7 米界限无交集。原宽场终局和附加界限结果分别保留。",
        "",
        "| 固定组 | T501 安全到达 | T786 安全到达 | 碰撞 | 超时 | 越界 | 缺测 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for cohort, group in stats.items():
        total = group["total"]
        label = DISTANCES.get(cohort, f"{cohort} 米")
        missing = group["engineering_censored"] + group["pending_audit"] + group["unattempted"]
        lines.append(f"| {label} | {group['T501_arrival']}/{total} | {group['arrival']}/{total} | "
                     f"{group['collision']} | {group['timeout']} | {group['boundary']} | {missing} |")
    total = sum(group["total"] for group in stats.values())
    original_arrived = sum(group["T501_arrival"] for group in stats.values())
    candidate_arrived = sum(group["arrival"] for group in stats.values())
    missing = sum(group["engineering_censored"] + group["pending_audit"] + group["unattempted"]
                  for group in stats.values())
    lines.append(f"| 合计 | {original_arrived}/{total} | {candidate_arrived}/{total} | "
                 f"{sum(group['collision'] for group in stats.values())} | "
                 f"{sum(group['timeout'] for group in stats.values())} | "
                 f"{sum(group['boundary'] for group in stats.values())} | {missing} |")
    if not missing:
        gains = sum(row["T501"] != "arrival" and row["T786"]["outcome"] == "arrival" for row in results)
        losses = sum(row["T501"] == "arrival" and row["T786"]["outcome"] != "arrival" for row in results)
        lines.extend(("", f"与 T501 同任务配对，T786 新增 {gains} 项到达，丢失 {losses} 项到达。"))
    censored = [row["T786"] for row in results if row["T786"]["outcome"] == "engineering_censored"]
    recovered = [row["T786"] for row in results if row["T786"].get("origin") == "engineering_recovery"]
    interrupted_steps = sum(row["charged_steps"] for row in censored)
    interrupted_steps += sum(row["prior_charged_steps"] for row in recovered)
    lines.extend(("", f"{len(censored) + len(recovered)} 条原始工程中断共消耗 {interrupted_steps:,} 个物理步，"
                  f"其中 {len(recovered)} 条已从原始重置补测并通过独审，{len(censored)} 条仍缺终局。"
                  "评估期间冻结模型，动态场景未进入本面板。",
                  "", "[逐条结果](STATIC_RESULTS.json) · [固定清单](FIXED_PANEL.json)"))
    path = DOC / "STATIC_RESULTS.md"
    temporary = path.with_suffix(".new")
    temporary.write_text("\n".join(lines) + "\n")
    temporary.replace(path)


def closeout(name):
    folder = blocks.folder(name)
    progress = blocks.read(folder / "PROGRESS.json")
    roles = [(progress["supervisor"], progress["startticks"])]
    roles += [(row["pid"], row["startticks"]) for row in progress["workers"].values()]
    assert all(blocks.base.service.startticks(pid) != ticks for pid, ticks in roles)
    files = [p for p in folder.rglob("*") if p.is_file() and p.name != "LOCAL_READBACK.json"]
    prior_auth = {"t502_frozen": blocks.base.PRIOR_AUTH,
                  "t502_frozen_recovery": blocks.base.AUTH}
    files.append(prior_auth.get(name, blocks.authorization(name)))
    if (folder / "CENSORED_AUDIT.json").exists():
        files.append(blocks.ENTRY.with_name("global_static_censored_audit.py"))
    records = [dict(path=str(p.relative_to(ROOT)), bytes=p.stat().st_size, sha256=blocks.sha(p))
               for p in sorted(files)]
    output = folder / "LOCAL_READBACK.json"
    blocks.base.write(output, dict(state="LOCAL_SHA256_READBACK_PASS", members=records,
                                  bytes=sum(row["bytes"] for row in records), remote_readback=False))
    index = blocks.read(output)
    for row in index["members"]:
        path = ROOT / row["path"]
        assert path.stat().st_size == row["bytes"] and blocks.sha(path) == row["sha256"]


if __name__ == "__main__":
    if sys.argv[1:] == ["report"]:
        write_report()
    else:
        assert len(sys.argv) == 3 and sys.argv[1] == "closeout"
        closeout(sys.argv[2])
