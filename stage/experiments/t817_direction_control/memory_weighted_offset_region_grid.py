"""Screen fixed continuous training corridors before choosing obstacle topology."""

import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_independent_region_screen as original
import memory_weighted_after_west_inner_arrivals as base
import memory_weighted_next_root_round as cycle
import memory_weighted_volume_two_readback as volume
from memory_weighted_post_gate_paired_source_screen import canonical_distance

ENTRY = Path(__file__).resolve()
DOC = cycle.DOC / "offset_grid_after_west_inner_arrivals"
RUN = cycle.RUN / DOC.name
SOURCE = cycle.DOC / "west_inner_westbound_terminal_post_gate_static" / "AUTHORIZATION.json"
FIELD = original.DOC / "AUTHORIZATION.json"
prior = original.prior
DIRECTIONS, lower, rotate_bounds = original.DIRECTIONS, original.lower, original.rotate_bounds
GRID = dict(origin=[-8.25, -9.25], shape=[34, 36], stride=.5, cell_width=.25)
SPANS = [3.7, 2.9]


def closed_roots():
    roots, _ = base.base.closed_roots()
    return roots + [cycle.read(base.ROOT_FILE)]


def distance(lo, hi, boxes, audit):
    witness = canonical_distance(lo, hi, boxes, audit)
    return witness["margin_m"], witness["box_index"]


def solve(auth, role):
    guard = cycle.worker_guard(RUN, auth, role)
    audit = role == "audit"
    index, boxes = cycle.load_coverage(base.RUN, role, guard)
    assert index["source_routes"] == 84 and len(boxes) == 18383 and index["exclusion_only"] == 9
    starts, goals = (np.asarray(index[k]) for k in ("start_identity_boxes", "goal_identity_boxes"))
    closed = closed_roots()
    assert len(closed) == index["closed_identity_records"]
    closed_starts = np.asarray([root["start"] for root in closed])
    closed_goals = np.asarray([root["goal"] for root in closed])

    atlas, topology, envelope, height = (cycle.read(cycle.ROOT / auth[k][role])
        for k in ("geometry", "topology", "envelope", "height_domain"))
    assert atlas["identity"] == topology["identity"] == envelope["identity"] == height["identity"]
    geoms = {g["id"]: g for g in topology["geometries"]}
    joints = {j["id"]: j for j in topology["joints"]}
    ids = [r["id"] for r in envelope["rows"]]
    pads = np.array([original.previous.previous.tilt_pad(geoms[i], joints, height["domain"]["tilt_deg_max"], audit)
                     for i in ids])[:, None]
    local_lo = np.array([r["lower_m"] for r in envelope["rows"]])-pads
    local_hi = np.array([r["upper_m"] for r in envelope["rows"]])+pads
    fields = np.asarray(auth["existing_field_boxes"])
    assert fields.shape == (4, 2, 2)
    assert auth["spans_m"] == SPANS and auth["goal_grid"] == GRID
    grid = auth["goal_grid"]
    half = grid["cell_width"]/2
    rows, admitted = [], []
    for span in auth["spans_m"]:
        for direction, vector in enumerate(DIRECTIONS):
            d = np.asarray(vector)
            side = np.abs(d[::-1])
            body_lo, body_hi = rotate_bounds(local_lo, local_hi, direction)
            for i,j in np.ndindex(tuple(grid["shape"])):
                if len(rows) % 32 == 0:
                    guard()
                goal = np.asarray(grid["origin"])+grid["stride"]*np.array([i,j])
                start = goal-span*d
                terminal, beyond = goal-1.30*d, goal+1.50*d
                sweep_lo = np.vstack((body_lo+np.minimum(start,goal)-half,
                                     body_lo+np.minimum(terminal,beyond)-half-.18*side))
                sweep_hi = np.vstack((body_hi+np.maximum(start,goal)+half,
                                     body_hi+np.maximum(terminal,beyond)+half+.18*side))
                field_values = [lower(min((sweep_lo-f[0]).min(),(f[1]-sweep_hi).min())) for f in fields]
                field_index = max(range(4),key=lambda k:field_values[k])
                field = field_values[field_index]
                start_gap = distance(start-half,start+half,starts,audit)[0]
                goal_gap = distance(goal-half,goal+half,goals,audit)[0]
                early_lo,early_hi = np.minimum(start+.15*d,terminal)-half,np.maximum(start+.15*d,terminal)+half
                late_lo,late_hi = np.minimum(terminal,goal-.65*d)-half,np.maximum(terminal,goal-.65*d)+half
                early, early_index = distance(early_lo,early_hi,boxes,audit)
                late, late_index = distance(late_lo,late_hi,boxes,audit)
                reverse_start = np.maximum(np.abs(closed_goals - start) - half, 0.)
                reverse_goal = np.maximum(np.abs(closed_starts - goal) - half, 0.)
                reverse_gaps = [lower(value) for value in np.maximum(
                    np.linalg.norm(reverse_start, axis=1), np.linalg.norm(reverse_goal, axis=1))]
                reverse = min(reverse_gaps) < .65
                passed = min(early, late, start_gap, goal_gap) >= .65 and field >= .30 and not reverse
                rows.append([span, direction, i, j, early, late, start_gap, goal_gap, field, field_index,
                             int(reverse), int(passed)])
                if not passed:
                    continue
                guard()
                # Inspect the two sweeps separately to preserve each geometry's bound.
                gaps1 = prior.vehicle.geometry_gaps(sweep_lo[:26],sweep_hi[:26],atlas["obstacles"],ids,guard,audit)
                gaps2 = prior.vehicle.geometry_gaps(sweep_lo[26:],sweep_hi[26:],atlas["obstacles"],ids,guard,audit)
                obstacles = {k:min(*gaps1[k].values(),*gaps2[k].values()) for k in atlas["obstacles"]}
                blockers = sorted(k for k,v in obstacles.items() if v<=0.)
                admitted.append(dict(span_m=span,direction=direction,cell=[i,j],goal_center=goal.tolist(),
                    start_center=start.tolist(),goal_lower=(goal-half).tolist(),goal_upper=(goal+half).tolist(),
                    field_index=field_index,margins_m=dict(early=early,late=late,start=start_gap,goal=goal_gap,field=field),
                    route_box_witnesses=[early_index,late_index],original_obstacle_minima_m=obstacles,
                    blocking_obstacles=blockers,original_body_pass=not blockers))
    # Ranking is frozen before observing the screen: fewer blocking original obstacles,
    # longer corridor, larger worst independence margin, then lattice order.
    admitted.sort(key=lambda r:(len(r["blocking_obstacles"]),-r["span_m"],
        -min(r["margins_m"][k] for k in ("early","late","start","goal")),r["direction"],r["cell"]))
    guard()
    return dict(state="STAGE_INDEPENDENT_REGIONS_SCREENED",source_routes=84,route_boxes=len(boxes),
        exclusion_only=9,closed_identity_records=len(closed),grid=grid,spans_m=auth["spans_m"],
        columns=["span_m","direction","i","j","early_m","late_m","start_m","goal_m","field_m","field_index","reverse_closed","pass"],
        cells=rows,admitted=admitted,admitted_count=len(admitted),screened_count=len(rows),
        native_initializations=0,native=0,native_physics_steps=0,model_calls=0,optimizer_steps=0,sampling_calls=0,acceptance=0)


def register():
    cycle.verified_close(base.DOC)
    inherited = cycle.read(base.DOC / "AUTHORIZATION.json")["inputs_sha256"]
    closing = [base.ROOT_FILE, base.base.ROOT_FILE, base.base.CLOSED,
               base.arrivals.STATIC_DOC / "CLOSED_ROOTS.json", base.arrivals.STATIC_DOC / "ROOT.json",
               base.arrivals.PAIR_DOC / "CLOSED_ROOT.json"]
    for path in closing:
        assert cycle.file_sha(path) == inherited[str(path.relative_to(cycle.ROOT))]
    source = cycle.read(SOURCE)
    config = {k: source[k] for k in ("geometry", "topology", "envelope", "height_domain", "evaluation_ids")}
    paths = [*(path for key in ("geometry", "topology", "envelope", "height_domain") for path in config[key].values()),
             config["evaluation_ids"]]
    for path in paths:
        assert cycle.file_sha(cycle.ROOT / path) == source["inputs_sha256"][path]
    config.update(goal_grid=GRID, spans_m=SPANS, existing_field_boxes=cycle.read(FIELD)["existing_field_boxes"])
    inputs = cycle.coverage_inputs(base.DOC, base.RUN) | {SOURCE, FIELD, DOC / "LITERATURE.md", *closing,
                                                          *(cycle.ROOT / path for path in paths)}
    cycle.register(DOC, RUN, ENTRY, "stage-memory-weighted-offset-region-grid", config, inputs)


def findings(result, status):
    if result is None:
        return "# 错半格区域筛查\n\n执行未完成。 [执行](EXECUTION.json)\n"
    assert result["screened_count"] == 9792
    lines = ["# 错半格区域筛查", "",
             f"9,792 个走廊中 {result['admitted_count']} 格通过空间门。主冷结果逐字节一致，零物理步和模型前向。", "",
             "| 排名 | 起点 → 目标 | 原障碍阻挡数 | 最小独立下界 m | 场界 m |",
             "|---:|---|---:|---:|---:|"]
    for rank, row in enumerate(result["admitted"], 1):
        m = row["margins_m"]
        gap = min(m[k] for k in ("early", "late", "start", "goal"))
        lines.append(f"| {rank} | {row['start_center']} → {row['goal_center']} | "
                     f"{len(row['blocking_obstacles'])} | {gap:.6f} | {m['field']:.6f} |")
    return "\n".join(lines) + "\n"


def solve_compact(auth, role):
    result = solve(auth, role)
    payload = json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n"
    assert len(payload.encode()) < (auth["run_bytes_max"] - 256 * 1024) // 2
    return result


if __name__ == "__main__":
    mode, = sys.argv[1:]
    with patch.object(cycle, "READBACK", volume.ENTRY):
        if mode == "register":
            register()
        elif mode == "close":
            cycle.close(DOC, RUN, ENTRY, findings)
        elif mode == "recover_backup":
            cycle.archive(DOC, RUN, ENTRY, recovery=True)
        elif mode == "supervise":
            cycle.run_worker(DOC, RUN, ENTRY, mode, solve_compact)
        else:
            result = solve_compact(cycle.read(DOC / "AUTHORIZATION.json"), mode)
            with (RUN / f"{mode}_result.json").open("x") as stream:
                stream.write(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
