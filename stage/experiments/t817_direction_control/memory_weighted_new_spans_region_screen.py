"""Once-only Stage region screening with two newly locked spans."""

from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_after_north_three_posts as previous


cycle = previous.cycle
DOC = cycle.DOC / "new_spans_region_screen"
RUN = cycle.RUN / DOC.name
ENTRY = Path(__file__).resolve()
SPANS = (2.4, 4.2)
BASELINE_SHA = "8aa3cc8dcc0c8781d4ae7a8ca4fc54091d74badc9c48cdd04e33facb1bc2b3d6"


def inputs():
    review = previous.DOC / "OFFLINE_REVIEW.json"
    report = cycle.read(review)
    assert report["admitted"] == 0 and report["route_boxes"] == 20991
    hashes = report["source_inputs_sha256"] | report["outputs_sha256"]
    paths = {review, *cycle.verified_index(previous.endpoints.DOC, (
        previous.endpoints.DOC / "CLOSED_ROOT.json",
        previous.endpoints.DOC / "COVERAGE_ADDITION.json"))}
    for name, digest in hashes.items():
        path = cycle.ROOT / name
        assert not any(sealed in name for sealed in cycle.FORBIDDEN)
        assert cycle.file_sha(path) == digest, name
        paths.add(path)
    return paths


def register():
    cycle.verified_close(previous.endpoints.DOC)
    cycle.register(DOC, RUN, ENTRY, "stage-memory-weighted-new-spans-region-screen",
                   dict(spans_m=list(SPANS), baseline_sha256=BASELINE_SHA, max_corridors=161184), inputs())


def solve(auth, role):
    guard = cycle.worker_guard(RUN, auth, role)
    index, boxes = cycle.load_coverage(previous.RUN, role, guard)
    assert index["coverage"]["sha256"] == auth["baseline_sha256"] == BASELINE_SHA
    rebuilt, new_boxes, roots = previous.combine(role, guard)
    assert np.array_equal(boxes, new_boxes)
    assert rebuilt["route_index"] == index["route_index"]
    assert len(roots) == 72 and len(index["route_index"]) == 96 and len(boxes) == 20991
    assert auth["spans_m"] == list(SPANS) and auth["max_corridors"] == 161184
    with patch.object(previous.previous, "SPANS", SPANS):
        admitted, rejects = previous.screen(index, boxes, roots, role, guard)
    return dict(state="STAGE_NEW_SPANS_REGIONS_AUDITED", spans_m=list(SPANS), baseline_sha256=BASELINE_SHA,
                screened_count=auth["max_corridors"], first_gate_rejections=rejects,
                admitted_count=len(admitted), admitted=admitted, native_initializations=0,
                native_physics_steps=0, model_calls=0, optimizer_steps=0)


def findings(result, status):
    title = "# 两个新跨度的独立区域筛查\n\n"
    if result is None:
        return title + "工程运行未完成，已保存执行状态和现有原件。 [执行记录](EXECUTION.json)\n"
    labels = dict(goal="目标身份", start="起点身份", reverse="反向身份",
                  field="全车场界", early="早段连续分离", late="晚段连续分离")
    table = ["| 首道失败门 | 走廊数 |", "|---|---:|"]
    table.extend(f"| {labels[key]} | {value:,} |" for key, value in result["first_gate_rejections"].items())
    status.update(admitted_count=result["admitted_count"], screened_count=result["screened_count"])
    statement = f"两个跨度共筛 {result['screened_count']:,} 个走廊，区域准入 {result['admitted_count']} 个。"
    statement += "主算与冷审逐字节一致。原生初始化、物理步、策略前向和学习均为零。 [执行记录](EXECUTION.json)"
    return title + statement + "\n\n" + "\n".join(table) + "\n"


if __name__ == "__main__":
    mode, = sys.argv[1:]
    with patch.object(cycle, "READBACK", previous.endpoints.zero.static.coverage.qualification.pair.volume.ENTRY):
        if mode == "register":
            register()
        elif mode == "close":
            cycle.close(DOC, RUN, ENTRY, findings)
        elif mode == "recover_backup":
            cycle.archive(DOC, RUN, ENTRY, recovery=True)
        else:
            cycle.run_worker(DOC, RUN, ENTRY, mode, solve)
