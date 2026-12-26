"""Recount the two development errors in Section 6.5 from stored predictions.

Usage: python3 -I -B t1090_check_direct_oof.py REVIEW.zip T1090_DIRECT_OOF.json
Python 3.9+, standard library only. Does not execute any code in either archive.
"""
import hashlib
import io
import json
import math
import sys
import zipfile
from pathlib import Path

DEV = "35ef4785b754abc8d99c997fdbff2904873a6a521c4c1ff76c95d6b3fb91b8b1"
OOF = "69cf7715d001ce85be197feaec7f65daa9e95bfea1c4b628c220873956037f84"


def checked(raw, digest):
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Wrong input or changed bytes: expected SHA-256 " + digest)
    return json.loads(raw)


def read_records(review, predictions):
    with zipfile.ZipFile(review) as outer:
        nested = outer.read("Review/Supplement_S1.zip")
    with zipfile.ZipFile(io.BytesIO(nested)) as inner:
        rows = checked(inner.read("Supplement_S1/development.json"), DEV)
    return rows, checked(Path(predictions).read_bytes(), OOF)


def evaluate(rows, saved):
    if len(rows) != 576 or set(saved) != {"ridge", "mlp", "target"}:
        raise ValueError("Expected three 192-start batches and two prediction arrays")
    if any(len(a) != 576 or not all(map(math.isfinite, a)) for a in saved.values()):
        raise ValueError("Invalid prediction or target array")
    folds = [[] for _ in range(6)]
    for i, row in enumerate(rows):
        if (row["batch"], row["index"]) != divmod(i, 192) or len(row["x"]) != 21:
            raise ValueError(f"Unexpected development row {i}")
        costs = [min(1., max(0., 1. - min(gaps) / .1)) for gaps in row["gaps"]]
        if len(costs) != 2 or any(abs(u-v) > 1e-12 for u, v in zip(costs, row["cost"])):
            raise ValueError(f"Clearance and cost disagree at row {i}")
        if row["cost"][0] - row["cost"][1] != saved["target"][i]:
            raise ValueError(f"Contrast order or target mismatch at row {i}")
        folds[(row["index"] // 4) % 6].append(i)

    def score(indices):
        out = {"starts": len(indices), "layouts": len({i // 4 for i in indices})}
        for method in ("ridge", "mlp"):
            err = [saved[method][i] - saved["target"][i] for i in indices]
            out[method] = {"rmse": math.sqrt(math.fsum(x*x for x in err) / len(err)),
                           "mae": math.fsum(map(abs, err)) / len(err)}
        return out

    result = [score(ids) for ids in folds]
    if any((s["layouts"], s["starts"]) != (24, 96) for s in result):
        raise ValueError("Development fold imbalance")
    pooled = score(range(len(rows)))
    if [format(pooled[m]["rmse"], ".5f") for m in ("ridge", "mlp")] != ["0.05314", "0.03585"]:
        raise ValueError("Section 6.5 does not match the archived predictions")
    return {"folds": result, "pooled": pooled}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    print(json.dumps(evaluate(*read_records(*sys.argv[1:])), indent=2, allow_nan=False))
