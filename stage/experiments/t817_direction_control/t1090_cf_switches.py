"""Count preference reversals and changes of the sole qualifying intervention.

Python 3.9+; supply the anonymous review ZIP or Supplement_S3.zip.
Only derived records are read. No archived programs, models or resampling are run.
"""
import hashlib
import io
import json
import math
import sys
import zipfile
from collections import Counter, defaultdict

SHA = "f6df968c07a0907a527eadb60f84b08d1b9974f7ccd001152d5afcb74517092a"


def check(ok, context):
    if not ok:
        raise ValueError(context)


def load(path):
    with zipfile.ZipFile(path) as pack:
        if "evidence.json" in pack.namelist():
            raw = pack.read("evidence.json")
        else:
            with zipfile.ZipFile(io.BytesIO(pack.read("Review/Supplement_S3.zip"))) as sub:
                raw = sub.read("evidence.json")
    check(hashlib.sha256(raw).hexdigest() == SHA, "Unexpected S3 evidence digest")
    return json.loads(raw)


def tally(rows):
    return dict(n=len(rows), layouts=len({(r[0], r[1] // 4) for r in rows}),
                role=sum(r[2] for r in rows), ensemble=sum(r[3] for r in rows),
                role_only=sum(r[2] and not r[3] for r in rows),
                ensemble_only=sum(r[3] and not r[2] for r in rows))


def label(row, nominal=False):
    valid = [k for k, ok in zip("SL", row["safe"]) if ok]
    if nominal and row["center"]:
        valid.append("N")
    return "".join(valid) or "-"


def is_switch(a, b):
    return len(a) == len(b) == 1 and "-" not in (a, b) and a != b


def count(data):
    check(len(data["panels"]) == 4, "Expected panels C to F")
    endpoint = defaultdict(list)
    cells = defaultdict(list)
    support = defaultdict(list)
    panel_support = defaultdict(list)
    excluded = Counter()
    patterns = Counter()
    examples, three, nominal_only = [], [], []
    for panel, rows in zip("CDEF", data["panels"]):
        check(len(rows) == 192, panel)
        for i, row in enumerate(rows):
            value = row["truth"]
            expected = [max(0., min(1., 1 - min(g) / .1)) for g in row["gaps"]]
            check(len(row["pred"]) == len(row["safe"]) == len(expected) == 2, (panel, i))
            check(all(map(math.isfinite, [value, *row["pred"]])), "Nonfinite input")
            check(abs(expected[0] - expected[1] - value) < 1e-10, (panel, i, "contrast"))
            hit = [abs(v) > 1e-12 and v*value > 0 for v in row["pred"]]
            category = label(row)
            if category in ("S", "L"):
                check((value < 0 if category == "S" else value > 0), "Wrong action order")
            if label(row, True) == "N":
                nominal_only.append([panel, i])
            endpoint[category, row["center"]].append((panel, i, *hit))
        # Within each layout the rows are far slow, far fast, near slow, near fast.
        for layout in range(48):
            side = "rear" if layout % 2 else "front"
            for factor, pairs in (("speed", [(0, 1), (2, 3)]), ("distance", [(0, 2), (1, 3)])):
                for u, v in pairs:
                    i, j = 4*layout+u, 4*layout+v
                    pair = (rows[i], rows[j])
                    ab = [label(q) for q in pair]
                    if is_switch(*[label(q, True) for q in pair]):
                        three.append([panel, i, j])
                    hit = [all(q["truth"]*q["pred"][m] > 0 and abs(q["pred"][m]) > 1e-12
                               for q in pair) for m in (0, 1)]
                    if is_switch(*ab):
                        examples.append(dict(panel=panel, first=i, second=j, sets=ab,
                                             nominal=[q["center"] for q in pair], correct=hit))
                    key = side + "_" + factor
                    if any(q["prefix"] < .05 or abs(q["truth"]) < .01 for q in pair):
                        excluded[key] += 1
                        continue
                    group = "reverse" if pair[0]["truth"]*pair[1]["truth"] < 0 else "same"
                    obs = (panel, i, *hit)
                    cells[key + "_" + group].append(obs)
                    if key == "rear_speed" and group == "reverse":
                        n = sum(t in ("S", "L") for t in ab)
                        support[n].append(obs)
                        panel_support[panel].append(obs)
                        patterns[" to ".join(ab)] += 1
        q = tally(panel_support[panel])
        check([q["n"], q["role"], q["ensemble"]] == data["cf_summary"][panel]["totals"][5:8],
              "Table 4 mismatch in " + panel)
    return dict(starts={k+("_nominal" if c else "_no_nominal"):tally(v) for (k,c),v in endpoint.items()},
                eligible={k:tally(v) for k,v in cells.items()}, excluded=dict(excluded),
                rear_speed_reversals={str(k):tally(v) for k,v in support.items()},
                rear_speed_patterns=dict(patterns), switches=examples, three_way_switches=three,
                nominal_only=nominal_only)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    print(json.dumps(count(load(sys.argv[1])), indent=2, sort_keys=True, allow_nan=False))
