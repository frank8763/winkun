"""Add ReportLab page furniture, headings and navigable outlines to the CJK pages."""
from pathlib import Path
from io import BytesIO
import os,sys,re
from pypdf import PdfReader,PdfWriter
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
assert os.sched_getaffinity(0)=={14}
root=Path(__file__).resolve().parents[3]
base=root/'stage/docs/day_20261206/global_static_fixed_panel'
proof=root/'stage/runs/t817_direction_control/t965_paper/proof'
title='非全向车辆的端到端强化学习导航'
stem=base/'STAGE_METHOD_20261215'
doc=PdfReader(proof/'body.pdf');final=PdfWriter()
pages=stem.with_suffix('.md').read_text().split('<!-- page -->')
assert len(doc.pages)==len(pages)==6
captions=['OVERVIEW','POLICY','OBJECTIVE','EXPERIMENT','BEHAVIOR','DISCUSSION']
for i,(page,raw) in enumerate(zip(doc.pages,pages,strict=True)):
    w,h=float(page.mediabox.width),float(page.mediabox.height);buf=BytesIO()
    c=canvas.Canvas(buf,pagesize=(w,h))
    blue=HexColor('#122F46');teal=HexColor('#006F6A');grey=HexColor('#4E6579')
    c.setFont('Helvetica-Bold',8.8);c.setFillColor(teal)
    c.drawString(46,h-33,'STAGE    /    ROBOT NAVIGATION                                   '+captions[i])
    c.setFillColor(grey);c.setFont('Helvetica',8.4)
    c.drawRightString(w-46,h-33,'METHOD STUDY     /     15 DEC 2026')
    c.setStrokeColor(teal);c.setLineWidth(1.15);c.line(46,h-43,w-46,h-43)
    c.setStrokeColor(HexColor('#CDDDDE'));c.setLineWidth(.6);c.line(46,45,w-46,45)
    c.setFont('Helvetica',8.2);c.drawString(46,29,'RECURRENT POLICY GRADIENTS     /     INTERNAL DRAFT')
    c.setFillColor(blue);c.setFont('Helvetica-Bold',9);c.drawRightString(w-46,29,f'{i+1:02d}    /    06')
    c.showPage();c.save()
    page.merge_page(PdfReader(BytesIO(buf.getvalue())).pages[0])
    final.add_page(page)
    final.add_outline_item(raw.strip().split('\n')[0].removeprefix('# '),i)
final.add_metadata({'/Title':title,'/Author':'Stage','/Subject':'T965 • 内部方法研究稿'})
pdf=stem.with_suffix('.pdf')
with pdf.open('wb') as f:final.write(f)
r=PdfReader(pdf)
links=[o.get_object()['/A']['/URI'] for p in r.pages for o in p.get('/Annots',[]) if '/A' in o.get_object()]
assert len(links)==5 and len(set(links))==5 and len(r.outline)==6
print(pdf,len(r.pages),len(links),len(r.outline))

