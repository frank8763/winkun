from pathlib import Path
from collections import Counter,defaultdict
import json, os, subprocess
import numpy as np
import t899_mit as t
from t888_dwell_report import checked
OUT=t.fixed.RUNS/"t899_mit_report"; DOC=t.base.DOC/"T899_MIT_RESULTS.md"
def main():
 data=[];members=[];total=0
 assert not subprocess.check_output(["systemctl","--user","list-units","--no-legend","--state=active,activating,deactivating","stage-t899-*"],text=True).strip()
 design=t.read(t.DESIGN)
 for name in t.NAMES:
  run=t.folder(name); audit,prog=checked(run)
  assert len(audit["rows"])==6 and prog["steps_recorded"]==audit["physics"]
  for j,row0 in enumerate(audit["rows"]):
   key=row0["task"]; card=design["cards"][key]; ep=run/f"roll_{j}/ep_00"
   with np.load(ep/"trace.npz") as z:
    raw=np.fromfile(ep/"physics.f64",dtype="<f8").reshape(-1,9)
    assert len(raw)==row0["steps"] and np.isfinite(raw).all()
    np.testing.assert_allclose(raw[:,7:9],t.positions(card["motion"],np.arange(1,len(raw)+1)),rtol=0,atol=1e-12)
    assert row0["moving_hit_packets"]==int(z["hits"].any(1).sum())
    h=z["hits"].any(1)
    row=dict(row0,mode=key[0],speed="scaled" if key.endswith("scaled") else "source",steps=int(len(raw)),
      min_center_m=float(np.linalg.norm(raw[:,:2]-raw[:,7:9],axis=1).min()),
      first_hit_step=int(np.flatnonzero(h)[0]*100) if h.any() else None,
      initial_lidar_m=float(6*z["states"][0,8:40].min()),trace=t.base.pin(ep/"trace.npz"))
   data.append(row); total+=row["steps"]; members += [ep/"trace.npz",ep/"physics.f64",run/"AUDIT.json"]
 counts=defaultdict(Counter)
 for r in data: counts[(r["mode"],r["speed"])][r["outcome"]]+=1
 rows=["# T899 MIT 公开双车场景迁移结果","",
 "T895 冻结策略仅在 Stage T502 原策略接口上运行。该轮使用作者仓库的 8 个双车预设，清空其余 T502 障碍，动态圆柱按对车直线运动。A 保留原几何，B 将几何等比放大到 12 米，C 为左右不对称近场扩展。source 保留作者对车偏好速度，scaled 将对车速度缩放到 Stage 标称 0.12 m/s 比例。每一格为一次运行，不能与论文表格直接排名。","",
 "| 组 | 对车速度 | 到达 | 碰撞 | 超时 | 越界 | 缺测 | 总步数 |","|---|---|---:|---:|---:|---:|---:|---:|"]
 for k in "ABC":
  for speed in ("source","scaled"):
   c=counts[(k,speed)]
   rows.append("| {} | {} | {} | {} | {} | {} | 0 | {:,} |".format(k,speed,c["arrival"],c["collision"],c["timeout"],c["boundary"],sum(r["steps"] for r in data if r["mode"]==k and r["speed"]==speed)))
 rows += ["","## 可比边界","",
 "论文报告的是全向机器人、周围行人状态输入和 500 个随机圆周场景。作者仓库的 8 项双车预设没有逐项论文成绩。本轮使用非全向 Stage 车辆、270° 48 束 6 米雷达和相对目标，属于场景迁移。不能据本表声称超过 CrowdNav、SARL 或 GA3C-CADRL。","",
 "## 逐项记录","",
 "| 任务 | 终局 | 对车命中雷达的决策包 | 首次命中步 | 最近中心距（米） | 首包中央量距（米） |","|---|---|---:|---:|---:|---:|"]
 for r in data:
  rows.append("| {} | {} | {} | {} | {:.3f} | {:.3f} |".format(r["task"],r["outcome"],r["moving_hit_packets"],r["first_hit_step"] if r["first_hit_step"] is not None else "—",r["min_center_m"],r["initial_lidar_m"]))
 rows += ["","本地逐件 SHA-256 读回通过，远端归档尚未读回。","", "## 结论","",
 "48 项共 {:,} 个物理步，全部独立审计通过，本地逐件读回。A 组原速度到达 {}/8，缩放对车到达 {}/8。B 组到达 {}/8 与 {}/8。C 组到达 {}/8 与 {}/8。速度比例改变了相遇时序，不能解释成单纯算法强弱。".format(total,counts[("A","source")]["arrival"],counts[("A","scaled")]["arrival"],counts[("B","source")]["arrival"],counts[("B","scaled")]["arrival"],counts[("C","source")]["arrival"],counts[("C","scaled")]["arrival"]), "",
 "[协议](T899_MIT_PROTOCOL.md) · [文献核对](T899_PRIMARY_REVIEW.md) · [作者原始场景代码](T899_MIT_SOURCES/test_cases.py.txt)"]
 DOC.write_text("\n".join(rows)+"\n")
 files=[DOC,Path(__file__).resolve(),t.DESIGN,t.PROTOCOL,t.base.BASE/"t899_mit_reset"/"STOP_RECORD.json",t.base.BASE/"t899_mit_reset_recovery"/"RESULT.json",*sorted(t.SOURCES.glob("*.txt"))]+members
 uniq=[]
 for p in files:
  if p not in uniq: uniq.append(p)
 rec=[dict(path=t.base.pin(p),bytes=p.stat().st_size,sha256=t.fixed.sha(p)) for p in uniq]
 OUT.mkdir(exist_ok=True)
 t.base.write(OUT/"CHECKED_RESULTS.json",dict(status="T899_AUDIT_PASS",measured=48,missing=0,steps=total,rows=data,summary={"{}_{}".format(k,s):dict(counts[(k,s)]) for k in "ABC" for s in ("source","scaled")},remote_readback=False))
 t.base.write(OUT/"LOCAL_READBACK.json",dict(state="LOCAL_SHA256_READBACK_PASS",members=rec,bytes=sum(x["bytes"] for x in rec),remote_readback=False))
 t.base.window.small.checked_members(OUT/"LOCAL_READBACK.json")
 print(dict(steps=total,summary={"{}_{}".format(k,s):dict(counts[(k,s)]) for k in "ABC" for s in ("source","scaled")}))
if __name__=="__main__":main()
