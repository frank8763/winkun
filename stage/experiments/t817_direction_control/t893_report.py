from pathlib import Path
import t892_report as report
import t893_clearance as exp

OUT=exp.fixed.RUNS/"t893_clearance_report"
DOC=exp.base.DOC/"T893_CLEARANCE_RESULTS.md"

if __name__=="__main__":
    report.finalize(exp,OUT,DOC,"T893 前轮横向包络与近场转向",
        "T892 未能保留原成功。本次以 T891 为父策略，使用前轮横向外缘上界和近场雷达投影改变转向。前轮的静态占据范围不能代表整车的运动净空。","T891","lidar",
        extra=(Path(__file__).resolve(),exp.PRECEDING/"LOCAL_READBACK.json",exp.GEOMETRY))
