"""Generate deterministic publication figures from the audited T874 sampled points."""

import argparse
from collections import defaultdict
import csv
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from three_arm_backup import RECEIPT_STATE, sync
import t874_narrow_outcome_trace_comparison as source


DOC = source.DOC.with_name("t875_narrow_coverage_figures")
RUN = source.RUN.with_name(DOC.name)
supervisor = source.supervisor
LABELS = {
    "w_prime": ("W′ (no correction)", "#66717D", "--"),
    "sparse_nominal": ("Center replay", "#13815B", "-"),
    "sparse_perturbed": ("Perturbed replay", "#B75024", "-"),
    "sparse_weighted": ("Response-weighted replay", "#255FA3", "-."),
    "full_perturbed": ("Perturbed replay", "#B75024", "-"),
    "full_weighted": ("Response-weighted replay", "#255FA3", "-."),
}
COLUMNS = (("32 labels per arm",("w_prime","sparse_nominal","sparse_perturbed","sparse_weighted")),
           ("320 labels per arm",("w_prime","full_perturbed","full_weighted")))
NAMES = ("Old task: dev_task6_21","New task: sector5")
PAIR_NAMES = ("Sparse: center vs perturbation","Sparse: perturbation vs response weighting",
              "Ordinary: full vs sparse","Response-weighted: full vs sparse")
PAIR_STYLE = (("#13815B","-"),("#255FA3","-"),("#B75024","--"),("#754C86","-."))
TERMINALS = {"goal":("o","Reached"),"collision":("X","Contact"),"timeout":("s","Timed out")}
DPI = 300


def points(path,outcomes):
    groups = defaultdict(list)
    goals = {}
    with path.open(newline="") as file:
        for row in csv.DictReader(file):
            key = row["task"],row["configuration"]
            assert key[0] in source.TASKS and key[1] in LABELS
            goal = float(row["goal_x_m"]),float(row["goal_y_m"])
            assert goals.setdefault(key,goal)==goal
            groups[key].append((int(row["physics_step"]),float(row["x_m"]),float(row["y_m"]),row["sample"]))
    assert len(groups) == 12
    result = {}
    for task in source.TASKS:
        result[task] = {}
        for label in LABELS:
            source_rows = groups[task,label]
            times = np.array([row[0] for row in source_rows],dtype=np.int64)
            xy = np.asarray([row[1:3] for row in source_rows],dtype=np.float64)
            assert all(row[-1]=="decision" for row in source_rows[:-1]) and source_rows[-1][-1]=="terminal"
            assert times[0]==0 and np.all(np.diff(times)>0) and np.isfinite(xy).all()
            assert times[-1]==outcomes[task][label]["physics"]
            result[task][label] = times,xy,np.array(goals[task,label])
    return result


def style_axes(ax):
    ax.grid(True,color="#E1E6EC",linewidth=.65)
    ax.set_axisbelow(True)
    ax.spines[["top","right"]].set_visible(False)
    for spine in ("left","bottom"):
        ax.spines[spine].set_color("#AAB5C1")
    ax.tick_params(color="#AAB5C1",labelsize=9)


def trajectory_figure(plt,data,outcomes):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle
    from matplotlib.ticker import MaxNLocator

    fig,axes = plt.subplots(2,2,figsize=(10.4,8.4))
    fig.subplots_adjust(left=.10,right=.98,bottom=.16,top=.82,wspace=.22,hspace=.36)
    fig.text(.1,.965,"Narrow-layout trajectories",fontsize=19,weight="bold",ha="left")
    fig.text(.1,.920,"Same reset and goal within each row. Curves connect recorded decision poses.",fontsize=10,ha="left")
    for row,task in enumerate(source.TASKS):
        traces = data[task]
        all_points = np.concatenate([xy for _,xy,_ in traces.values()])
        low,high = all_points.min(axis=0)-.35,all_points.max(axis=0)+.35
        for col,(title,keys) in enumerate(COLUMNS):
            ax = axes[row,col]
            style_axes(ax)
            for label in keys:
                _,xy,goal = traces[label]
                _,color,dash = LABELS[label]
                outcome = outcomes[task][label]
                terminal = next(key for key in TERMINALS if outcome[key])
                marker,_ = TERMINALS[terminal]
                ax.plot(*xy.T,color=color,linestyle=dash,linewidth=1.6,alpha=.94)
                ax.scatter(*xy[-1],marker=marker,s=42,color=color,edgecolor="white",linewidth=.65,zorder=5)
            _,initial_xy,goal = traces["w_prime"]
            ax.add_patch(Circle(goal,.2,facecolor="#DCEBF4",edgecolor="#294B5F",linewidth=.85,zorder=0))
            ax.scatter(*initial_xy[0],marker="^",s=41,facecolor="white",edgecolor="#182739",linewidth=1,zorder=5)
            ax.set_xlim(low[0],high[0])
            ax.set_ylim(low[1],high[1])
            ax.set_aspect("equal",adjustable="box")
            ax.xaxis.set_major_locator(MaxNLocator(6))
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.set_xlabel("x (m)",labelpad=3)
            if col==0:
                ax.set_ylabel("y (m)",labelpad=3)
            ax.set_title(f"{NAMES[row]}  |  {title}",fontsize=10.5,weight="bold",loc="left",pad=8)
    lines = [Line2D([0],[0],label=text,color=color,linestyle=dash,linewidth=1.6)
             for token in ("w_prime","sparse_nominal","sparse_perturbed","sparse_weighted")
             for text,color,dash in (LABELS[token],)]
    marks = [Line2D([0],[0],label=text,color="#314256",marker=marker,linestyle="None",markersize=6)
             for marker,text in (*TERMINALS.values(),("^","Start"),("o","Goal region (0.2 m)"))]
    marks[-1].set_markerfacecolor("#DCEBF4")
    fig.legend(handles=lines,loc="lower center",bbox_to_anchor=(.53,.067),ncol=4,frameon=False,fontsize=9)
    fig.legend(handles=marks,loc="lower center",bbox_to_anchor=(.53,.020),ncol=5,frameon=False,fontsize=9)
    return fig


def separation_figure(plt,data,result):
    from matplotlib.ticker import FuncFormatter

    fig,axes = plt.subplots(1,2,figsize=(10.4,4.65),sharey=True)
    fig.subplots_adjust(left=.105,right=.98,bottom=.25,top=.77,wspace=.17)
    fig.text(.105,.94,"When the closed-loop paths separate",fontsize=19,weight="bold",ha="left")
    fig.text(.105,.87,"Common decision steps only. Exact zero separations are omitted from the log scale.",
             fontsize=10,ha="left")
    for index,task in enumerate(source.TASKS):
        ax = axes[index]
        style_axes(ax)
        for pair,name,(color,dash) in zip(result["comparisons"][task],PAIR_NAMES,PAIR_STYLE,strict=True):
            left_t,left,_ = data[task][pair["left"]]
            right_t,right,_ = data[task][pair["right"]]
            n = pair["common_decisions"]
            assert np.array_equal(left_t[:n],right_t[:n])
            separation = np.linalg.norm(left[:n]-right[:n],axis=1)
            assert float(separation.max()) == pair["max_aligned_position_difference_m"]
            y = np.where(separation>0,separation,np.nan)
            ax.semilogy(left_t[:n],y,label=name,color=color,linestyle=dash,linewidth=1.5)
        ax.axhline(.01,color="#818996",linewidth=1,linestyle=":",label="1 cm reference")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value,_: f"{value/1000:g}"))
        ax.set_xlabel("Physics steps (thousands)",labelpad=6)
        ax.set_title(NAMES[index],fontsize=11,weight="bold",loc="left",pad=9)
    axes[0].set_ylabel("Planar separation (m)",labelpad=7)
    handles,labels = axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,bbox_to_anchor=(.54,.035),loc="lower center",ncol=3,frameon=False,fontsize=8.6)
    return fig


def solve(auth,audit):
    isolated = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    assert sync.read(source.DOC/"EXECUTION.json")["audit_pass"]
    assert sync.read(source.DOC/"REMOTE_HEAD.json")["backup"] == source.RECEIPT_STATE
    prior = sync.read(source.RUN/"main_result.json")
    series = source.RUN/"main_trajectory_points.csv"
    assert sync.file_sha(series) == prior["series_sha256"] == auth["series_sha256"]
    data = points(series,prior["outcomes"])
    role = "audit" if audit else "main"
    files = {}
    with tempfile.TemporaryDirectory(prefix="mpl-",dir=RUN) as config:
        os.environ["MPLCONFIGDIR"] = config
        os.environ["MPLBACKEND"] = "Agg"
        import matplotlib
        from matplotlib import pyplot as plt

        assert matplotlib.__version__ == auth["matplotlib_version"]
        plt.switch_backend("Agg")
        plt.rcParams.update({"font.family":"DejaVu Sans","svg.fonttype":"none",
                             "svg.hashsalt":"stage-t875","axes.labelcolor":"#182739",
                             "text.color":"#182739","xtick.color":"#273950","ytick.color":"#273950"})
        for label,figure in (("trajectories",trajectory_figure(plt,data,prior["outcomes"])),
                             ("separation",separation_figure(plt,data,prior))):
            supervisor.check_resources()
            for format in ("svg","png"):
                file = RUN/f"{role}_{label}.{format}"
                tags = {"Date":None,"Creator":"Stage T875"} if format=="svg" else {"Software":"Stage T875"}
                figure.savefig(file,dpi=DPI,metadata=tags)
                files[f"{label}.{format}"] = dict(sha256=sync.file_sha(file),bytes=file.stat().st_size)
            plt.close(figure)
    assert time.time() < auth["stop_epoch"]
    return dict(state="AUDITED_PAPER_FIGURES_RENDERED",series_sha256=auth["series_sha256"],files=files,
                native_physics_steps=0,optimizer_steps=0,model_calls=0,
                duration_contract=dict(native=0,physics=0,commands=0,figures=2,formats=2),
                elapsed_seconds=time.monotonic()-started,isolation_sampled_seconds=isolated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise",action="store_true")
    mode.add_argument("--audit",action="store_true")
    args = parser.parse_args()
    auth = sync.read(DOC/"AUTHORIZATION.json")
    if args.supervise:
        supervisor.DOC,supervisor.RUN,supervisor.ENTRY = DOC,RUN,Path(__file__).resolve()
        supervisor.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        supervisor.PAUSE_ON_OVERLAP = True
        supervisor.main()
    else:
        result = solve(auth,args.audit)
        role = "audit" if args.audit else "main"
        with (RUN/f"{role}_result.json").open("x") as stream:
            json.dump(result,stream,indent=2,allow_nan=False)
            stream.write("\n")
