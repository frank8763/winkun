"""Build the local exclusion index and screen two complementary offset grids."""

from itertools import accumulate, product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import memory_weighted_after_east_inner_arrivals as prior
import memory_weighted_after_staggered_timeouts as timeout
import memory_weighted_north_rank11_wall_closure as qualification
import memory_weighted_north_rank11_wall_endpoints as endpoints


cycle = qualification.cycle
reference, screen = qualification.reference, qualification.screen
grid = reference.grid
DOC = cycle.DOC / "remaining_regions_after_north_rank11"
RUN = cycle.RUN / DOC.name
ENTRY = Path(__file__).resolve()
GRIDS = (((-8.50, -9.25), (35, 36)), ((-8.25, -9.50), (34, 37)))
SPANS = (3.7, 2.9)
HALF = .125


def guard():
    pass


def local_coverage(role):
    audit = role == "audit"
    baseline, old_boxes = cycle.load_coverage(screen.RUN, role, guard)
    assert baseline["source_routes"] == 86 and len(old_boxes) == 19077
    inherited, source_rows = qualification.extra_boxes(guard, audit)
    for index, item in enumerate(source_rows):
        path = cycle.ROOT / item["path"]
        item.update(sha256=cycle.file_sha(path), coverage_boxes=item.pop("boxes"),
                    historical_physics_steps=item.pop("physics"), exclusion_only=index >= 2)
    manifest = cycle.read(endpoints.DOC / "COVERAGE_ADDITION.json")
    new_rows = manifest["added_routes"]
    north = cycle.read(endpoints.DOC / "CLOSED_ROOT.json")["root"]
    south = cycle.read(qualification.CLOSED_SOUTH)["root"]
    assert north == cycle.read(qualification.ROOT_FILE)
    with patch.multiple(timeout, PAIR_RUN=endpoints.RUN, ROOT_FILE=qualification.ROOT_FILE):
        newest = timeout.additions(role, north, new_rows, guard)
    additions = [*inherited, *newest]
    boxes = np.concatenate([old_boxes, *additions]).astype("<f8")
    tracks = [*baseline["route_index"], *source_rows, *new_rows]
    assert len(tracks) == len({row["path"] for row in tracks}) == 94
    assert len(boxes) == 20816 and sum(map(len, newest)) == 694
    assert not any(name in row["path"] for name in cycle.FORBIDDEN for row in tracks)
    ending = list(accumulate(map(len, additions), initial=len(old_boxes)))
    offsets = [*baseline["coverage"]["group_offsets"], *ending[1:]]
    assert len(offsets) == len(tracks) + 1 and offsets[-1] == len(boxes)
    identities = {key: baseline[key + "_identity_boxes"] + [[r[key], r[key]] for r in (south, north)]
                  for key in ("start", "goal")}
    closed = [*screen.closed_roots(), south, north]
    assert len(closed) == baseline["closed_identity_records"] + 2
    rows, admitted = prior.rescreen(baseline["admitted"], boxes, np.array(identities["start"]),
                                   np.array(identities["goal"]), closed, guard, audit)
    return dict(source_routes=len(tracks), route_index=tracks, route_boxes=len(boxes), added_rank11_boxes=694,
                group_offsets=offsets, exclusion_only=sum(row["exclusion_only"] for row in tracks),
                start_identity_boxes=identities["start"], goal_identity_boxes=identities["goal"],
                closed_identity_records=len(closed), regions=rows, admitted=admitted,
                admitted_count=len(admitted), screened_count=len(rows)), boxes, closed


def geometry_sources(role):
    auth = cycle.read(qualification.BASE / "AUTHORIZATION.json")
    keys = ("geometry", "topology", "envelope", "height_domain")
    paths = [auth[key][role] for key in keys]
    for name in paths:
        assert cycle.file_sha(cycle.ROOT / name) == auth["inputs_sha256"][name]
    atlas, topo, envelope, height = [cycle.read(cycle.ROOT / name) for name in paths]
    assert atlas["identity"] == topo["identity"] == envelope["identity"] == height["identity"]
    shapes = {r["id"]: r for r in topo["geometries"]}
    joints = {r["id"]: r for r in topo["joints"]}
    ids = [r["id"] for r in envelope["rows"]]
    pad = np.array([reference.tilt_pad(shapes[i], joints, height["domain"]["tilt_deg_max"], role == "audit")
                    for i in ids])[:, None]
    lo = np.array([r["lower_m"] for r in envelope["rows"]]) - pad
    hi = np.array([r["upper_m"] for r in envelope["rows"]]) + pad
    return atlas["obstacles"], ids, lo, hi


def screen_offset(index, boxes, closed, role):
    audit = role == "audit"
    starts, goals = [np.asarray(index[key + "_identity_boxes"]) for key in ("start", "goal")]
    closed_start = np.asarray([item["start"] for item in closed])
    closed_goal = np.asarray([item["goal"] for item in closed])
    field = np.asarray(cycle.read(grid.FIELD)["existing_field_boxes"])
    obstacles, ids, lo, hi = geometry_sources(role)
    distance, gaps = grid.canonical_distance, reference.geometry.vehicle.geometry_gaps
    winners = []
    for number, (origin, shape) in enumerate(GRIDS):
        for span, (direction, vector) in product(SPANS, enumerate(grid.DIRECTIONS)):
            travel = np.asarray(vector)
            lateral = .18 * np.abs(travel[::-1])
            body_lo, body_hi = grid.rotate_bounds(lo, hi, direction)
            for cell in np.ndindex(shape):
                goal = np.array(origin) + .5 * np.array(cell)
                start = goal - span * travel
                target_gap = distance(goal - HALF, goal + HALF, goals, audit)["margin_m"]
                start_gap = distance(start - HALF, start + HALF, starts, audit)["margin_m"]
                if min(target_gap, start_gap) < .65:
                    continue
                reverse_a = np.linalg.norm(np.maximum(np.abs(closed_goal - start) - HALF, 0.), axis=1)
                reverse_b = np.linalg.norm(np.maximum(np.abs(closed_start - goal) - HALF, 0.), axis=1)
                if grid.lower(np.maximum(reverse_a, reverse_b).min()) < .65:
                    continue
                terminal, beyond = goal - 1.30 * travel, goal + 1.50 * travel
                lower = np.vstack((body_lo + np.minimum(start, goal),
                                   body_lo + np.minimum(terminal, beyond) - lateral)) - HALF
                upper = np.vstack((body_hi + np.maximum(start, goal),
                                   body_hi + np.maximum(terminal, beyond) + lateral)) + HALF
                reserves = [grid.lower(min((lower - a).min(), (b - upper).min())) for a, b in field]
                field_index = int(np.argmax(reserves))
                if reserves[field_index] < .30:
                    continue
                sections = ((start + .15 * travel, terminal), (terminal, goal - .65 * travel))
                witness = [distance(np.minimum(a, b) - HALF, np.maximum(a, b) + HALF, boxes, audit)
                           for a, b in sections]
                early, late = (item["margin_m"] for item in witness)
                if min(early, late) < .65:
                    continue
                regions = [gaps(lower[k:k+26], upper[k:k+26], obstacles, ids, guard, audit) for k in (0, 26)]
                blockers = sorted(o for o in obstacles if min(m for region in regions
                                  for m in region[o].values()) <= 0.)
                winners.append(dict(grid=number, cell=list(cell), span_m=span, direction=direction,
                                    start_center=start.tolist(), goal_center=goal.tolist(), field_index=field_index,
                                    margins_m=dict(early=early, late=late, start=start_gap, goal=target_gap,
                                                   field=reserves[field_index]),
                                    witnesses=witness, blocking_obstacles=blockers))
    winners.sort(key=lambda r: (len(r["blocking_obstacles"]), -r["span_m"],
                 -min(r["margins_m"][key] for key in ("early", "late", "start", "goal")),
                 r["direction"], r["grid"], r["cell"]))
    return winners


def diagonal_screen(index, boxes, closed, role):
    audit = role == "audit"
    starts, goals = [np.asarray(index[key + "_identity_boxes"]) for key in ("start", "goal")]
    old_start = np.asarray([r["start"] for r in closed])
    old_goal = np.asarray([r["goal"] for r in closed])
    field = np.asarray(cycle.read(grid.FIELD)["existing_field_boxes"])
    obstacles, ids, lo, hi = geometry_sources(role)
    distance, gaps = grid.canonical_distance, reference.geometry.vehicle.geometry_gaps
    rows = []
    for lattice, (origin, shape) in enumerate(GRIDS):
        for span, turns in product(SPANS, (1, 3, 5, 7)):
            yaw = turns * np.pi / 4
            travel = np.array([np.cos(yaw), np.sin(yaw)])
            side = np.array([-travel[1], travel[0]])
            frame = np.vstack((travel, side))
            body_center = ((lo + hi) / 2) @ frame
            body_half = ((hi - lo) / 2) @ np.abs(frame)
            body_lo, body_hi = body_center - body_half, body_center + body_half
            for cell in np.ndindex(shape):
                goal = np.array(origin) + .5 * np.array(cell)
                start = goal - span * travel
                sg = distance(start - HALF, start + HALF, starts, audit)["margin_m"]
                gg = distance(goal - HALF, goal + HALF, goals, audit)["margin_m"]
                if min(sg, gg) < .65:
                    continue
                rev_start = np.linalg.norm(np.maximum(abs(old_goal - start) - HALF, 0.), axis=1)
                rev_goal = np.linalg.norm(np.maximum(abs(old_start - goal) - HALF, 0.), axis=1)
                if grid.lower(np.maximum(rev_start, rev_goal).min()) < .65:
                    continue

                terminal, beyond = goal - 1.30 * travel, goal + 1.50 * travel
                starts_xy, ends_xy = np.stack((start, terminal)), np.stack((goal, beyond))
                lateral = np.stack((np.zeros(2), .18 * abs(side))) + HALF
                lower = body_lo[None] + (np.minimum(starts_xy, ends_xy) - lateral)[:, None, :]
                upper = body_hi[None] + (np.maximum(starts_xy, ends_xy) + lateral)[:, None, :]
                reserves = [grid.lower(min((lower - a).min(), (b - upper).min())) for a, b in field]
                winner = int(np.argmax(reserves))
                if reserves[winner] < .30:
                    continue

                sections = ((start + .15 * travel, terminal), (terminal, goal - .65 * travel))
                witness = []
                for a, b in sections:
                    count = int(np.ceil(np.linalg.norm(b - a) / .10))
                    points = np.linspace(a, b, count + 1)
                    band_lo = np.minimum(points[:-1], points[1:]) - HALF
                    band_hi = np.maximum(points[:-1], points[1:]) + HALF
                    contour_lo, contour_hi = band_lo.min(0) - .65001, band_hi.max(0) + .65001
                    local = boxes[((boxes[:, 1] >= contour_lo) & (boxes[:, 0] <= contour_hi)).all(axis=1)]
                    if len(local) and any(distance(i, j, local, audit)["margin_m"] < .65
                                          for i, j in zip(band_lo, band_hi, strict=True)):
                        break
                    witness.append(min((distance(i, j, boxes, audit) for i, j in zip(band_lo, band_hi, strict=True)),
                                       key=lambda r: (r["margin_m"], r["box_index"])))
                if len(witness) != 2 or min(r["margin_m"] for r in witness) < .65:
                    continue
                p, q = [gaps(a, b, obstacles, ids, guard, audit) for a, b in zip(lower, upper, strict=True)]
                blockers = sorted(o for o in obstacles if min(*p[o].values(), *q[o].values()) <= 0.)
                rows.append(dict(grid=lattice, cell=list(cell), span_m=span, eighth_turn=turns, yaw_rad=float(yaw),
                                 start_center=start.tolist(), goal_center=goal.tolist(), field_index=winner,
                                 margins_m=dict(early=witness[0]["margin_m"], late=witness[1]["margin_m"],
                                                start=sg, goal=gg, field=reserves[winner]),
                                 blocking_obstacles=blockers, witnesses=witness))
    rows.sort(key=lambda r: (len(r["blocking_obstacles"]), -r["span_m"],
              -min(r["margins_m"][key] for key in ("early", "late", "start", "goal")),
              r["eighth_turn"], r["grid"], r["cell"]))
    return rows


def verify_sources():
    paths = {ENTRY, DOC / "PROTOCOL.md",
             qualification.ROOT_FILE, qualification.CLOSED_SOUTH,
             endpoints.DOC / "COVERAGE_ADDITION.json", endpoints.DOC / "CLOSED_ROOT.json"}
    sources = [screen.DOC, endpoints.DOC, *(folder for folder, _, _, _ in qualification.SOURCES)]
    for doc in sources:
        cycle.verified_close(doc)
        paths.update(doc / name for name in ("RESTORE_INDEX.json", "BACKUP_READBACK_RECEIPT.json"))
    for doc, run, _, _ in (*qualification.SOURCES, (endpoints.DOC, endpoints.RUN, None, None)):
        tracks = [run / role / "physics.f64" for role in endpoints.ROLES]
        cycle.verified_index(doc, tracks)
        paths.update(tracks)
    for doc, evidence in ((endpoints.DOC, ("COVERAGE_ADDITION.json", "CLOSED_ROOT.json")),
                          (qualification.SOUTH, ("CLOSED_ROOT.json",))):
        cycle.verified_index(doc, [doc / name for name in evidence])
    assert cycle.read(endpoints.DOC / "CLOSED_ROOT.json")["outcomes"] == ["timeout", "timeout"]
    paths.update(cycle.coverage_inputs(screen.DOC, screen.RUN))
    return {str(path.relative_to(cycle.ROOT)): cycle.file_sha(path) for path in sorted(paths)}


def publish():
    cycle.quiet()
    assert not RUN.exists()
    assert not (DOC / "OFFLINE_REVIEW.json").exists()
    pins = verify_sources()
    outputs = []
    with TemporaryDirectory(prefix="rank11_coverage_", dir=RUN.parent) as temporary:
        pending = Path(temporary) / "result"
        pending.mkdir()
        for role in endpoints.ROLES:
            result, boxes, closed = local_coverage(role)
            assert result["admitted_count"] == 0
            offset = screen_offset(result, boxes, closed, role)
            diagonal = diagonal_screen(result, boxes, closed, role)
            target = pending / role
            target.mkdir()
            chunks = []
            for index, block in enumerate(np.array_split(boxes, 4)):
                path = target / f"coverage_{index:02}.f64"
                payload = block.tobytes()
                path.write_bytes(payload)
                chunks.append(dict(file=path.name, boxes=len(block), sha256=cycle.runner.core.sha(payload)))
            result["coverage"] = dict(chunks=chunks, group_offsets=result.pop("group_offsets"),
                                      sha256=cycle.runner.core.sha(boxes.tobytes()))
            result.update(state="LOCAL_OFFLINE_COVERAGE_REVIEW", added_north_rank11_source_count=2,
                          offset_cardinal=dict(screened=20144, admitted=offset),
                          offset_diagonal=dict(screened=20144, admitted=diagonal), native=0,
                          native_initializations=0, native_physics_steps=0, model_calls=0,
                          optimizer_steps=0, new_experiment_registrations=0)
            path = pending / f"{role}_result.json"
            cycle.write(path, result)
            outputs.append(path)
        assert outputs[0].read_bytes() == outputs[1].read_bytes()
        assert all((pending / "main" / c["file"]).read_bytes() ==
                   (pending / "audit" / c["file"]).read_bytes() for c in result["coverage"]["chunks"])
        assert all(cycle.file_sha(cycle.ROOT / k) == v for k, v in pins.items())
        pending.rename(RUN)
    cycle.write(DOC / "OFFLINE_REVIEW.json", dict(state="LOCAL_OFFLINE_COVERAGE_PUBLISHED",
        source_inputs_sha256=pins, outputs_sha256={
            str(path.relative_to(cycle.ROOT)): cycle.file_sha(path)
            for path in sorted(RUN.rglob("*")) if path.is_file()},
        route_records=result["source_routes"], coverage_boxes=result["route_boxes"],
        newly_merged_rank11_boxes=694, reported_admitted=result["admitted_count"],
        offset_cardinal_admitted=len(offset), offset_diagonal_admitted=len(diagonal),
        native_physics_steps=0, native=0))
    print(result["coverage"]["sha256"], len(boxes), len(offset), len(diagonal))


if __name__ == "__main__":
    publish()
