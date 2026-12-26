"""Draw the two excluded diagonal examples from S1. The input is the review ZIP or S1."""
from pathlib import Path
from html import escape
import sys
import runpy

studies = runpy.run_path(str(Path(__file__).with_name("t1090_ab_sets.py")))["load"](sys.argv[1])
ink,muted,teal,gray,rule = "#152E41","#455A6A","#006960","#526978","#BDC9CE"
print('<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="600" viewBox="0 0 1200 600" role="img" aria-labelledby="title desc">')
print('<title id="title">Observed clearance by command at two crossing layouts</title>')
print('<desc id="desc">Each row or column varies just one pedestrian. Opposite corners change both. Only smaller drive qualifies at A L00 and B L168. The opposite corners have larger drive alone at A L03 and nominal drive alone at B L171.</desc>')
print('<rect width="1200" height="600" fill="white"/>')

def text(x,y,s,size=17,col=ink,bold=False,align="start"):
    print(f'<text x="{x}" y="{y}" font-family="Liberation Sans, Arial, sans-serif" font-size="{size}" font-weight="{700 if bold else 400}" text-anchor="{align}" fill="{col}">{escape(s)}</text>')
def line(x,y,w,h,col=rule):
    print(f'<line x1="{x}" y1="{y}" x2="{x+w}" y2="{y+h}" stroke="{col}" stroke-width="1.2"/>')
def marker(x,y,yes):
    if yes:print(f'<circle cx="{x}" cy="{y}" r="5" fill="{teal}"/>')
    else:print(f'<circle cx="{x}" cy="{y}" r="4.3" stroke="{gray}" stroke-width="1.5" fill="white"/>')

text(28,39,"Which commands met the 50 mm criterion?",28,ink,True)
marker(790,32,True);text(804,39,"Qualified",19,teal,True)
marker(938,32,False);text(952,39,"Below threshold",19,gray)
line(28,61,1144,0)
for idx,(letter,first,levels,title) in enumerate([("A",0,("slow","fast"),"Speed profiles"),("B",168,("far","near"),"Lateral positions")]):
    left=28+idx*588
    x0=left+95
    text(left,99,f"{letter}   {title}",22,ink,True)
    for col in range(2):
        text(x0+228*col+114,137,"Rear "+levels[col],18,ink,True,"middle")
    for row in range(2):
        y0=154+row*169
        text(left+37,y0+79,"Front",18,ink,True,"middle")
        text(left+37,y0+101,levels[row],18,ink,True,"middle")
        for col in range(2):
            x=x0+228*col
            num=first+row*2+col
            rec=studies[letter]["starts"][num]
            data=[rec["arms"][j] for j in (1,0,2)]
            assert all(q["goal"] for q in data)
            passed=[min(q["gap"])>=.05 for q in data]
            names=["Smaller","Nominal","Larger"]
            label={0:"None",3:"All three"}.get(sum(passed))
            if label is None:
                assert sum(passed)==1
                label=names[passed.index(True)]+" only"
            print(f'<rect x="{x+1}" y="{y0+1}" width="226" height="40" fill="#EAF2F3"/>')
            text(x+17,y0+27,f"L{num:02d}",17,muted,True)
            text(x+210,y0+27,label,18,ink,True,"end")
            for k,(name,q,ok) in enumerate(zip(names,data,passed)):
                y=y0+70+35*k
                marker(x+23,y-6,ok)
                text(x+39,y,name,17,teal if ok else gray,ok)
                text(x+207,y,f'{1000*min(q["gap"]):.2f}',18,teal if ok else gray,ok,"end")
    for i in range(3):
        line(x0+228*i,154,0,338)
        line(x0,154+169*i,456,0)
line(28,515,1144,0)
text(28,548,"Values are measured minimum clearances in mm. All 24 branches reached the goal.",19,ink)
text(28,578,"Rows vary the rear pedestrian. Columns vary the front pedestrian. Opposite corners change both and are excluded.",19,muted)
print('</svg>')
