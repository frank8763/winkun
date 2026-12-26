"""Reconcile ranking and clearance in Studies A and B. Python 3.9+, standard library.

Pass the anonymous review archive or Supplement_S1.zip. No archive code is run.
"""
from collections import Counter
from pathlib import Path
import hashlib
import io
import json
import sys
import zipfile

DIGEST = "22ff4912a20def4744d62ef484bb626c7a5cabe854bb93775b388f81049cd2f6"
METHODS = ("direct", "sorted", "split")


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def load(path):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != DIGEST:
        with zipfile.ZipFile(io.BytesIO(data)) as outer:
            data = outer.read("Review/Supplement_S1.zip")
    require(hashlib.sha256(data).hexdigest() == DIGEST, "S1 input digest")
    with zipfile.ZipFile(io.BytesIO(data)) as s:
        return {k: json.loads(s.read(f"Supplement_S1/study_{k}.json")) for k in "AB"}


def report(study):
    starts, pairs = study["starts"], study["pairs"]
    require(len(starts) == len(pairs) == 192, "Incomplete panel")
    sets, signs = [], []
    for i, row in enumerate(starts):
        require(row["index"] == i and row["key"] == f"L{i:02d}", "Start order")
        labels = [arm["goal"] and min(arm["gap"]) >= .05 for arm in row["arms"]]
        require(labels == [row["center"], *row["safe"]], "Inconsistent clearance label")
        sets.append("".join(k for k, yes in zip("NSL", labels) if yes))
        costs = [max(0., min(1., 1-min(g)/.1)) for g in row["gaps"]]
        require(abs(costs[0]-costs[1]-row["delta"]) < 1e-10, "Contrast sign or scale")
        signs.append(0 if row["prefix"] < .05 or abs(row["delta"]) < .01
                     else 1 if row["delta"] > 0 else -1)

    def correct(i, method):
        pred = starts[i]["pred"][method]
        return abs(pred) > 1e-12 and pred*starts[i]["delta"] > 0

    def subset(selection):
        return {k: sum(all(correct(i, k) for i in (q["a"], q["b"])) for q in selection)
                for k in METHODS} | dict(n=len(selection), layouts=len({q["family"] for q in selection}),
                                        starts=len({q[t] for q in selection for t in ("a", "b")}))

    require(Counter(q[k] for q in pairs for k in ("a", "b")) == Counter({i:2 for i in range(192)}),
            "Each start must occur in two comparisons")
    for q in pairs:
        i, j = q["a"], q["b"]
        require(i//4 == j//4 == q["family"] and i < j, "Invalid layout")
        require(i ^ j == {"front":2, "rear":1}[q["side"]], "Wrong single-factor pair")
        product = signs[i]*signs[j]
        require(q["group"] == {-1:"reverse", 1:"same", 0:"weak"}[product], "Eligibility or group")
    edges = [(q["a"], q["b"]) for q in pairs]
    require(len(set(edges)) == 192, "Repeated pair")
    diagonals = [(k+a, k+b) for k in range(0,192,4) for a,b in ((0,3),(1,2))]
    two = [x.replace("N", "") for x in sets]

    def switches(graph, labels):
        return [[i, j] for i,j in graph if len(labels[i]) == len(labels[j]) == 1 and labels[i] != labels[j]]

    reverse = [q for q in pairs if q["group"] == "reverse"]
    by_count = {}
    for n in range(3):
        group = [q for q in reverse if sum(len(two[q[t]]) == 1 for t in ("a", "b")) == n]
        by_count[n] = subset(group)
        by_count[n]["singletons"] = sorted({q[t] for q in group for t in ("a", "b") if len(two[q[t]]) == 1})
    counts = {}
    for key in ("S", "L"):
        ids = [i for i,v in enumerate(two) if v == key]
        require(all(signs[i] == (1 if key == "L" else -1) for i in ids), "Unexpected sole-action contrast")
        counts[key] = dict(starts=len(ids), nominal_also=sum("N" in sets[i] for i in ids),
                           errors={m: [i for i in ids if not correct(i,m)] for m in METHODS})
    return dict(arms=Counter(x or "-" for x in sets), sole_interventions=counts,
                pairs={k: subset([q for q in pairs if q["group"] == k]) for k in ("same", "reverse")},
                excluded=sum(q["group"] == "weak" for q in pairs),
                stable_reverse=subset([q for q in reverse if not q["switched"]]),
                reverse_by_singleton_count=by_count,
                reverse_patterns=Counter((two[q["a"]] or "-")+" to "+(two[q["b"]] or "-") for q in reverse),
                two_arm_switches=switches(edges,two), three_arm_switches=switches(edges,sets),
                excluded_diagonals=dict(two_arm=switches(diagonals,two),three_arm=switches(diagonals,sets)))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    original = load(sys.argv[1])
    results = {s: report(v) for s,v in original.items()}
    results["A_layout_0"] = [dict(index=q["index"], minimum_mm=[1000*min(arm["gap"]) for arm in q["arms"]],
                                  risk_difference=q["delta"]) for q in original["A"]["starts"][:4]]
    print(json.dumps(results, indent=2, sort_keys=True, allow_nan=False))
