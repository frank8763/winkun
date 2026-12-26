"""Rank two new spans against the expanded Stage avoidance index."""

from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_after_short_pair as coverage


cycle = coverage.cycle
region = coverage.baseline.previous
DOC = cycle.DOC / "short_pair_fresh_region_screen"
RUN = cycle.RUN / DOC.name
ENTRY = Path(__file__).resolve()
SPANS = (2.15, 3.15)
BASELINE = "8b527e42290350ad50c2053598fade37f027c7279348de0267a6029d9a603319"
COUNT = 161184


def register():
    status = cycle.verified_close(coverage.DOC)
    assert status["state"] == "INDEPENDENT_AUDIT_PASS"
    assert status["main_and_cold_byte_identical"] and status["coverage_state"] == "UPDATE_COMPLETE"
    assert (status["source_routes"], status["route_boxes"], status["closed_identity_records"]) == (98, 21565, 74)
    inputs = cycle.coverage_inputs(coverage.DOC, coverage.RUN)
    origin = coverage.DOC / "AUTHORIZATION.json"
    for name, digest in cycle.read(origin)["inputs_sha256"].items():
        assert not any(token in name for token in cycle.FORBIDDEN)
        source = cycle.ROOT / name
        assert cycle.file_sha(source) == digest, name
        inputs.add(source)
    inputs.update((origin, coverage.DOC / "EXECUTION.json"))
    cycle.register(DOC, RUN, ENTRY, "stage-short-pair-fresh-region-screen",
                   dict(spans_m=list(SPANS), baseline_sha256=BASELINE, max_corridors=COUNT), inputs)


def solve(auth, role):
    guard = cycle.worker_guard(RUN, auth, role)
    official, boxes = cycle.load_coverage(coverage.RUN, role, guard)
    own, rebuilt, closed = coverage.combine(role, guard)
    assert official["coverage"]["sha256"] == auth["baseline_sha256"] == BASELINE
    assert np.array_equal(boxes, rebuilt) and len(closed) == official["closed_identity_records"] == 74
    assert all(official[k] == own[k] for k in ("route_index", "start_identity_boxes", "goal_identity_boxes"))
    assert len(boxes) == 21565 and len(official["route_index"]) == 98
    assert auth["spans_m"] == list(SPANS) and auth["max_corridors"] == COUNT
    with patch.object(region.previous, "SPANS", SPANS):
        admitted, rejections = region.screen(official, boxes, closed, role, guard)
    assert sum(rejections.values()) + len(admitted) == COUNT
    return dict(state="STAGE_SHORT_PAIR_FRESH_REGION_AUDITED", source_routes=98, route_boxes=len(boxes),
                closed_identity_records=len(closed), spans_m=list(SPANS), coverage_sha256=BASELINE,
                screened_count=COUNT, first_gate_rejections=rejections, admitted_count=len(admitted),
                admitted=admitted, native_initializations=0, native_physics_steps=0, model_calls=0,
                optimizer_steps=0)


def findings(result, status):
    title = "# 更新排重后的两个新跨度区域筛查\n\n"
    if result is None:
        status["screen_state"] = "REGION_SCREEN_INCOMPLETE"
        return title + "筛查缺测，执行及原始日志已保存。 [执行](EXECUTION.json)\n"
    count = result["admitted_count"]
    status.update(screen_state="REGION_SCREEN_COMPLETE", admitted_count=count, screened_count=COUNT)
    labels = dict(goal="目标身份", start="起点身份", reverse="反向身份",
                  field="全车场界", early="早段连续分离", late="晚段连续分离")
    failures = "\n".join(f"| {labels[k]} | {v:,} |" for k, v in result["first_gate_rejections"].items())
    return (title + f"共筛 {COUNT:,} 条走廊，区域准入 {count} 条，"
            "主冷逐字节一致。新增物理步、初始化、策略调用和学习为零。 [执行](EXECUTION.json)\n\n"
            "| 首道失败门 | 走廊数 |\n|---|---:|\n" + failures + "\n")


if __name__ == "__main__":
    mode, = sys.argv[1:]
    with patch.object(cycle, "READBACK", coverage.east.zero.static.VOLUME):
        if mode == "register":
            register()
        elif mode == "close":
            cycle.close(DOC, RUN, ENTRY, findings)
        elif mode == "recover_backup":
            cycle.archive(DOC, RUN, ENTRY, recovery=True)
        else:
            cycle.run_worker(DOC, RUN, ENTRY, mode, solve)
