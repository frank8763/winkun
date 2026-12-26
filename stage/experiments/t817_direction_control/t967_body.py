"""Use the existing Stage CJK renderer for the method supplement body."""
from t967_figure import D,src,W,H,cairo,blocks,paint
import os
assert os.sched_getaffinity(0)=={14}
pages=(D/'STAGE_ACTION_EVIDENCE_20261215.md').read_text().split('<!-- page -->')
assert len(pages)==3
proof=src/'proof';proof.mkdir(exist_ok=True)
sf=cairo.PDFSurface(str(proof/'body.pdf'),W,H);c=cairo.Context(sf)
for j,raw in enumerate(pages,1):
    items=list(blocks(raw));size=12.2
    while paint(c,items,j,size,False)>780 and size>9.6:size-=.05
    y=paint(c,items,j,size,True)
    print(j,round(size,2),round(y,1))
    assert y<790 and size>=9.6
    c.show_page()
sf.finish()
