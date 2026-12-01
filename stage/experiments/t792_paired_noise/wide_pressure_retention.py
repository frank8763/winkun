"""Four fixed D/W episodes on the two archived wide-course pressure starts."""
from pathlib import Path
import sys

import independent_retention as screen


P, panel, runner = screen.P, screen.panel, screen.runner
DOC = panel.BASE / 'wide_pressure_retention'
OUT = P.RUNS / 't792_wide_pressure_retention'
TASKS = ('wide117_8m_dev6_LEFT_25', 'wide117_80_dev6_RIGHT_00')
PREFIX = 'stage-day-t792-wide-pressure'
LIMITS = dict(main=185, audit=30, sync=60)
ENTRY = Path(__file__).resolve()
UNITS = {mode: f'{PREFIX}-{mode}.service' for mode in LIMITS}
SUPERVISOR = f'{PREFIX}-supervisor.service'

screen.PLAN = DOC / 'PLAN.json'
screen.TASKS = TASKS
screen.ORDER = (('W', TASKS[0]), ('D', TASKS[0]), ('D', TASKS[1]), ('W', TASKS[1]))
screen.PHYSICS, screen.SLOT = 186668, 2**20
screen.ADMISSION_MIB, screen.OUTER_SECONDS = 22, 340
screen.USER_SOURCE = '同意本轮准入+22 MiB。只跑四次宽场压力点配对闭环，留出 dev_task6_00。'
paths = [path.relative_to(P.ROOT) for path in (Path(screen.__file__), ENTRY, DOC)]
screen.DOC = P.DOC = runner.DOC = panel.DOC = screen.Parent.DOC = DOC
screen.OUT = runner.OUT = panel.OUT = screen.Parent.OUT = OUT
screen.PATHS = runner.PATHS = paths
screen.UNITS = runner.UNITS = UNITS
screen.SUPERVISOR = runner.SUPERVISOR = SUPERVISOR
screen.LIMITS = runner.LIMITS = LIMITS
screen.ENTRY = runner.ENTRY = ENTRY
panel.OWN, panel.ADMISSION = 4*2**20 + 256*1024, 10721479884 + 22*2**20


def launch():
    plan = P.read(screen.PLAN)
    ranking = P.read(P.checked(plan['ranking_source']))
    assert tuple(ranking['shortlist']) == TASKS
    screen.launch()


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode in ('main', 'audit'):
        screen.scientific(mode)
    else:
        {'preflight': screen.preflight, 'launch': launch,
         'supervise': runner.supervise, 'transport': runner.transport}[mode]()
