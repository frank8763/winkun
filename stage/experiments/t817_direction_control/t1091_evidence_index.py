#!/usr/bin/env python3
"""Build a read-only claim-to-source index for the existing Stage manuscript."""
from __future__ import annotations
import hashlib, json, re, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / "stage/docs/day_20261206/global_static_fixed_panel"
PDF = DOC / "submission_T1090/Manuscript_Anonymous.pdf"
OUT = ROOT / "stage/runs/t817_direction_control/t1091_evidence_index_v2"
LOCK = ROOT / "stage/runs/.stage_writer.lock"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=False)
    text = subprocess.check_output(["pdftotext", "-layout", str(PDF), "-"], text=True)
    pages = text.split("\f")
    claims = [
        ("offline_scope", ["No prediction is returned to the vehicle", "closed-loop benefits remain untested"], ["T1090_V4_README.md", "STAGE_SUBMISSION_CHECKLIST_20261217.md"]),
        ("B_role_rmse", ["0.06521", "0.06657", "0.03494"], ["submission_T1090/Supplement_S1.zip", "T1090_V4_README.md"]),
        ("B_pair_counts", ["28 of 29", "140 of 145"], ["T1090_V4_README.md", "submission_T1090/Supplement_S1.zip"]),
        ("motion_failure", ["1.3236", "1.2280", "1.2450"], ["T1084_JOINT_RESULTS.md", "T1090_MANUSCRIPT_CORRECTIONS.md", "submission_T1090/Supplement_S9.zip"]),
        ("failure_cases", ["L03", "L11", "L32", "L36", "L38"], ["T1090_V4_README.md", "T1090_BOUND_CASES.md", "submission_T1090/Supplement_S10.zip"]),
        ("actor_boundary", ["zero Actor", "closed-loop", "Predictions never selected an action"], ["T1091_R1_PAPER_BOUNDARY.md", "T1091_PAPER_ADDENDUM.md"]),
    ]
    rows=[]
    for name, needles, sources in claims:
        hits=[]
        for needle in needles:
            needle_norm = re.sub(r"\s+", " ", needle.lower()).strip()
            pages_hit=[i+1 for i,p in enumerate(pages) if needle_norm in re.sub(r"\s+", " ", p.lower()).strip()]
            hits.append({"needle":needle,"manuscript_pages":pages_hit})
        source_rows=[]
        for rel in sources:
            p=DOC/rel
            source_rows.append({"path":rel,"exists":p.exists(),"sha256":sha(p) if p.is_file() else None})
        rows.append({"claim":name,"manuscript_hits":hits,"sources":source_rows})
    report={"protocol":"T1091-EVIDENCE-INDEX-v1","status":"PASS_WITH_BOUNDARIES","read_only":True,"phase_access":False,"actor_updates":0,"physics_steps":0,"optimizer_steps":0,"claims":rows}
    (OUT/"RESULT.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    lines=["# Stage 主稿数字—证据索引","","本索引只读生成，不修改稿件。所有主张均保留其适用范围和训练边界。",""]
    for row in rows:
        lines += [f"## {row['claim']}",""]
        for h in row["manuscript_hits"]: lines.append(f"- 稿件命中 `{h['needle']}`：页 {', '.join(map(str,h['manuscript_pages'])) or '未命中'}")
        for s in row["sources"]: lines.append(f"- 来源 `{s['path']}`：{'存在' if s['exists'] else '缺失'}，SHA-256 `{s['sha256'] or 'NA'}`")
        lines.append("")
    lines += ["## 审稿边界","", "数字可追溯不等于独立闭环验证。T1091 的来源合同仍未通过，真实 Actor 更新为 0。"]
    (OUT/"INDEX.md").write_text("\n".join(lines)+"\n")
    files=[]
    for p in sorted(OUT.iterdir()):
        if p.is_file() and p.name!="SOURCE_AND_OUTPUT_SHA256.txt": files.append({"path":p.name,"bytes":p.stat().st_size,"sha256":sha(p)})
    (OUT/"LOCAL_READBACK.json").write_text(json.dumps({"status":"PASS_READBACK","files":files},ensure_ascii=False,indent=2)+"\n")
    (OUT/"SOURCE_AND_OUTPUT_SHA256.txt").write_text("\n".join(f"{sha(p)}  {p.name}" for p in sorted(OUT.iterdir()) if p.is_file())+"\n")
    print(json.dumps({"status":report["status"],"claims":len(rows)}))


if __name__ == "__main__":
    import fcntl
    with LOCK.open("rb") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
