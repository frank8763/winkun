"""Rebuild the full Chinese methods manuscript from source pages and audit plots."""
from pathlib import Path
from io import BytesIO
import os,sys,re
assert os.sched_getaffinity(0)<=(set(range(8,16))|set(range(24,32)))
root=Path(__file__).resolve().parents[3]
D=root/'stage/docs/day_20261206/global_static_fixed_panel'
proof=root/'stage/runs/t817_direction_control/t968_report/proof'
stem=D/'STAGE_PAIRED_METHOD_20261215'
pages=stem.with_suffix('.md').read_text().split('<!-- page -->')
titles=['OVERVIEW','POLICY','OBJECTIVE','NAVIGATION','INTERVENTION','MATCHED PAIRS','MEMORY','CALIBRATION','DISCUSSION','REFERENCES']
assert len(pages)==len(titles)
if sys.argv[1]=='render':
    from t962_manuscript import cairo,blocks,paint,W,H
    proof.mkdir(exist_ok=True)
    sf=cairo.PDFSurface(str(proof/'body.pdf'),W,H)
    c=cairo.Context(sf)
    for i,raw in enumerate(pages,1):
        content=list(blocks(raw));size=12.15
        while paint(c,content,i,size,False)>775 and size>9.5:size-=.05
        h=paint(c,content,i,size,True)
        print(i,round(size,2),round(h,1))
        assert h<790 and size>=9.5
        c.show_page()
    sf.finish()
else:
    from pypdf import PdfReader,PdfWriter
    from reportlab.pdfgen import canvas
    from reportlab.lib.colors import HexColor
    src=PdfReader(proof/'body.pdf');dest=PdfWriter()
    for i,(page,raw) in enumerate(zip(src.pages,pages,strict=True)):
        w,h=float(page.mediabox.width),float(page.mediabox.height);buf=BytesIO()
        c=canvas.Canvas(buf,pagesize=(w,h))
        blue=HexColor('#122F46');teal=HexColor('#006F6A');grey=HexColor('#4E6579')
        c.setFillColor(teal);c.setFont('Helvetica-Bold',8.8)
        c.drawString(46,h-33,'STAGE    /    ROBOT NAVIGATION')
        c.drawCentredString(w/2,h-33,titles[i])
        c.setFillColor(grey);c.setFont('Helvetica',8.4)
        c.drawRightString(w-46,h-33,'RESEARCH DRAFT     /     15 DEC 2026')
        c.setStrokeColor(teal);c.setLineWidth(1.15);c.line(46,h-43,w-46,h-43)
        c.setStrokeColor(HexColor('#CDDDDE'));c.setLineWidth(.6);c.line(46,45,w-46,45)
        c.setFont('Helvetica',8.2);c.drawString(46,29,'NONHOLONOMIC NAVIGATION      /      ACTION-CONDITIONED RISK')
        c.setFillColor(blue);c.setFont('Helvetica-Bold',9);c.drawRightString(w-46,29,f'{i+1:02d}    /    {len(pages):02d}')
        c.showPage();c.save()
        page.merge_page(PdfReader(BytesIO(buf.getvalue())).pages[0])
        dest.add_page(page)
        dest.add_outline_item(raw.strip().splitlines()[0].removeprefix('# '),i)
    dest.add_metadata({'/Title':pages[0].splitlines()[0][2:],'/Author':'Stage','/Subject':'T965–T968 • 中文方法研究稿'})
    pdf=stem.with_suffix('.pdf')
    with pdf.open('wb') as f:dest.write(f)
    r=PdfReader(pdf)
    links=[o.get_object()['/A']['/URI'] for p in r.pages for o in p.get('/Annots',[]) if '/A' in o.get_object() and '/URI' in o.get_object()['/A']]
    assert len(r.outline)==len(pages) and len(links)==len(set(links))>=8
    print(pdf,len(r.pages),len(links),len(r.outline))
