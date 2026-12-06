"""Correct the clipped trajectory title without changing its scientific inputs."""

import argparse
import json
import os
from pathlib import Path
import tempfile
import time

from three_arm_backup import RECEIPT_STATE, sync
import t875_narrow_coverage_figures as original


DOC = original.DOC.with_name("t876_trajectory_title_layout_repair")
RUN = original.RUN.with_name(DOC.name)
supervisor = original.supervisor


def solve(auth,audit):
    isolation = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    assert sync.read(original.DOC/"EXECUTION.json")["audit_pass"]
    assert sync.read(original.DOC/"REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    result = sync.read(original.RUN/"main_result.json")
    proof = sync.read(original.source.RUN/"main_result.json")
    points = original.source.RUN/"main_trajectory_points.csv"
    assert sync.file_sha(points) == proof["series_sha256"] == result["series_sha256"] == auth["series_sha256"]
    assert result["files"]["separation.svg"]["sha256"] == auth["retained_separation_svg_sha256"]
    assert sync.file_sha(original.RUN/"main_separation.svg") == auth["retained_separation_svg_sha256"]
    data = original.points(points,proof["outcomes"])
    role = "audit" if audit else "main"
    files,positions = {},[]
    with tempfile.TemporaryDirectory(prefix="mpl-",dir=RUN) as folder:
        os.environ["MPLCONFIGDIR"] = folder
        os.environ["MPLBACKEND"] = "Agg"
        import matplotlib
        from matplotlib import pyplot as plt

        assert matplotlib.__version__ == auth["matplotlib_version"]
        plt.rcParams.update({"font.family":"DejaVu Sans","svg.fonttype":"none",
                             "svg.hashsalt":"stage-t876","axes.labelcolor":"#182739",
                             "text.color":"#182739","xtick.color":"#273950","ytick.color":"#273950"})
        fig = original.trajectory_figure(plt,data,proof["outcomes"])
        for position,axis in enumerate(fig.axes):
            row,col = divmod(position,2)
            axis.set_title("",loc="left")
            axis.set_title(f"{original.NAMES[row]}\n{original.COLUMNS[col][0]}",
                           loc="center",fontsize=10.5,weight="bold",pad=8)
        for legend in fig.legends:
            for label,handle in zip(legend.get_texts(),legend.legend_handles,strict=True):
                if label.get_text() == "Start":
                    handle.set_markerfacecolor("white")
        fig.canvas.draw()
        canvas = fig.bbox
        renderer = fig.canvas.get_renderer()
        for axis in fig.axes:
            bounds = axis.title.get_window_extent(renderer)
            assert canvas.x0+5 <= bounds.x0 <= bounds.x1 <= canvas.x1-5
            assert canvas.y0+5 <= bounds.y0 <= bounds.y1 <= canvas.y1-5
            positions.append([float(value) for value in (bounds.x0,bounds.y0,bounds.x1,bounds.y1)])
        supervisor.check_resources()
        for format in ("svg","png"):
            path = RUN/f"{role}_trajectories.{format}"
            tags = {"Date":None,"Creator":"Stage T876"} if format=="svg" else {"Software":"Stage T876"}
            fig.savefig(path,dpi=original.DPI,metadata=tags)
            files[format] = dict(sha256=sync.file_sha(path),bytes=path.stat().st_size)
        plt.close(fig)
    assert time.time() < auth["stop_epoch"]
    return dict(state="TRAJECTORY_TITLE_LAYOUT_VERIFIED",files=files,title_bounds=positions,
                source_series_sha256=auth["series_sha256"],
                retained_separation_svg_sha256=auth["retained_separation_svg_sha256"],
                native_physics_steps=0,optimizer_steps=0,model_calls=0,
                duration_contract=dict(native=0,physics=0,commands=0,figures=1,formats=2),
                elapsed_seconds=time.monotonic()-started,isolation_sampled_seconds=isolation)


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
