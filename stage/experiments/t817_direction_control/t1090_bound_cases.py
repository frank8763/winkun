"""Check the 3.6 s Bound decisions in Table 9 from the two saved S10 panels.

Use Python 3.9+ with the review ZIP or Supplement_S10.zip. No archived code is run.
"""
import hashlib
import io
import json
import math
import sys
import zipfile

RECORDS = "b1ac4c391379cf9f6543eaa266fb4eee0a1f39733e877e3d67804069d6c43998"
EXPECTED = "05022b802b3dc758e0307eb1d6bce2f017db9ae455a063f0adfbe14beadea3d5"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_s10(path):
    def get(z, name, digest):
        raw = z.read(name)
        require(hashlib.sha256(raw).hexdigest() == digest, "Input mismatch in " + name)
        return json.loads(raw)
    with zipfile.ZipFile(path) as outer:
        if "Review/Supplement_S10.zip" in outer.namelist():
            return read_s10(io.BytesIO(outer.read("Review/Supplement_S10.zip")))
        return get(outer, "records.json", RECORDS)["panels"], get(outer, "expected.json", EXPECTED)["early"]


def analyse(rows, reference):
    require(len(rows) == 64, "Incomplete panel")
    truth, point, bound, mm = [], [], [], []
    for i, r in enumerate(rows):
        obs, raw, adjusted = r["observed"], r["rank"], r["scores"]["Bound"]
        require(r["arrived"] == [True, True], "Arrival condition differs")
        require(all(len(a) == 2 and all(map(math.isfinite, a)) for a in (obs, raw, adjusted)), "Invalid scores")
        require(all(b <= a + 1e-12 for a, b in zip(raw, adjusted)), "Allowance increased a score")
        truth.append(tuple(x >= .05 for x in obs))
        point.append(tuple(x >= .05 for x in raw))
        bound.append(tuple(x > .05 + 1e-12 for x in adjusted))
        require(point[i][1] == bound[i][1] == truth[i][1], "A mismatch")
        require((raw[0] >= .05) == (raw[0] > .05 + 1e-12), "Boundary convention affected U")
        mm.append([1000*x[0] for x in (obs, raw, adjusted)])

    def switches(sets):
        return {i for i in range(64) if i % 4 < 2 and sum(sets[i]) == sum(sets[i+2]) == 1
                and sets[i] != sets[i+2]}

    actual = switches(truth)

    def errors(sets):
        predicted = switches(sets)
        return dict(missed=[i for i in range(64) if truth[i][0] and not sets[i][0]],
                    incorrect=[i for i in range(64) if not truth[i][0] and sets[i][0]],
                    detected=sorted(i for i in actual if all(sets[j] == truth[j] for j in (i, i+2))),
                    fake=sorted(predicted - actual))

    before, after = errors(point), errors(bound)
    require(sorted(actual) == reference["actual"], "Wrong switch pairs")
    for k, ids in after.items():
        ref = reference["U"] if k in ("missed", "incorrect") else reference
        require(ids == ref[k], "Mismatch in " + k)
    cases = {}
    for i in sorted(actual):
        a, b = mm[i], mm[i+2]
        cases[i] = dict(slow_mm=a, fast_mm=b, fast_minus_slow_mm=[y-x for x,y in zip(a,b)],
                        mean_error_mm=[((a[k]-a[0]) + (b[k]-b[0]))/2 for k in (1,2)])
    changed = [i for i in range(64) if point[i][0] != bound[i][0]]
    require(all(point[i][0] for i in changed), "Unexpected new permission")
    return dict(qualifying_U=sum(t[0] for t in truth), point=before, adjusted=after,
                removed_false=[i for i in changed if not truth[i][0]],
                added_misses=[i for i in changed if truth[i][0]],
                changes_mm={i: mm[i] for i in changed}, switches=cases)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    panels, expected = read_s10(sys.argv[1])
    print(json.dumps({h: analyse(panels[h], expected[h]["Bound"]) for h in ("H1", "H2")},
                     indent=2, allow_nan=False))
