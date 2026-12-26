"""Study D figure from derived records. Requires pycairo and Liberation Sans."""
import cairo,json,math,sys
from pathlib import Path
data=json.load(sys.stdin) if '--stream' in sys.argv else json.loads(Path(__file__).with_name('study_D.json').read_bytes())
rows=data['starts']
W,H=1120,615
surface=cairo.ImageSurface(cairo.FORMAT_ARGB32,2*W,2*H)
c=cairo.Context(surface);c.scale(2,2)
ink='#152e42';muted='#465b68';grid='#d9e4e9';blue='#2c628d';rust='#af502f';teal='#007971'
def color(s):c.set_source_rgb(*(int(s[i:i+2],16)/255 for i in (1,3,5)))
def text(x,y,s,size=15,col=ink,bold=False,pos=0):
    c.select_font_face('Liberation Sans',cairo.FONT_SLANT_NORMAL,cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
    c.set_font_size(size)
    w=c.text_extents(s).x_advance
    x-=pos*w
    assert -1<x and x+w<W+1,(s,x,w)
    color(col);c.move_to(x,y);c.show_text(s)
def line(x,y,a,b,col=grid,width=1):
    color(col);c.set_line_width(width);c.move_to(x,y);c.line_to(a,b);c.stroke()
def marker(x,y,k,r=4):
    color(blue if k==0 else rust)
    if k==0:c.arc(x,y,r,0,2*math.pi)
    else:c.move_to(x,y-r-1);c.line_to(x+r+1,y+r);c.line_to(x-r-1,y+r);c.close_path()
    c.fill_preserve();color('#ffffff');c.set_line_width(.7);c.stroke()
color('#ffffff');c.paint()
text(30,35,'A    Absolute error per layout',21,ink,True)
text(544,35,'B    Both directions correct on reversal pairs',21,ink,True)
pairs=[]
for j in range(48):
    u=rows[4*j:4*j+4]
    pairs.append([sum(abs(v['delta']-v['pred'][k]) for v in u)/4 for k in ('split','joint')])
limit=math.ceil(max(map(max,pairs))/.02)*.02
left,bottom,length=91,472,363
for i in range(5):
    x=left+length*i/4;y=bottom-length*i/4
    line(x,bottom,x,bottom-length);line(left,y,left+length,y)
    text(x,bottom+23,f'{limit*i/4:.3f}',13,muted,False,.5)
    text(left-10,y+4,f'{limit*i/4:.3f}',13,muted,False,1)
line(left,bottom,left,bottom-length,muted);line(left,bottom,left+length,bottom,muted)
c.set_dash([4,4]);line(left,bottom,left+length,bottom-length,muted,1.3);c.set_dash([])
for i,(x,y) in enumerate(pairs):marker(left+x*length/limit,bottom-y*length/limit,i%2,4.5)
for j,name in enumerate(['Front varied','Rear varied']):
    marker(112+173*j,74,j,5);text(125+173*j,79,name,15,muted)
text(272,524,'Original person-specific MAE',16,ink,True,.5)
c.save();c.translate(24,491);c.rotate(-math.pi/2);text(200,0,'Joint supervision MAE',16,ink,True,.5);c.restore()
for x,t in [(548,'Contrast'),(772,'Layouts'),(878,'Original'),(1014,'Joint')]:
    text(x,80,t,15,muted,True,0 if x==548 else .5)
for i,(factor,label) in enumerate([('speed','Distance held'),('distance','Speed held'),('conflict','Far-fast vs near-slow')]):
    for j,side in enumerate(('front','rear')):
        y=130+64*(i*2+j)
        if j==0:line(542,y-29,1095,y-29)
        r=data['sides'][side][factor+'_reverse'];n=r['n']
        marker(551,y-3,j,4)
        text(567,y+2,label,15,ink)
        text(772,y+2,str(r['layouts']),16,ink,False,.5)
        for name,x,col in [('split',878,muted),('joint',1014,teal)]:
            b=r[name]['both'] if n else 0
            text(x,y+1,f'{b} / {n}' if n else 'NA',16,col,True,.5)
            if n:
                line(x-47,y+14,x+47,y+14,grid,5)
                if b:line(x-47,y+14,x-47+94*b/n,y+14,col,5)
line(540,487,1094,487)
text(548,516,'The diagonal contrast is separate from the two matched contrasts.',15,muted)
line(30,548,1092,548)
text(30,576,'Each point averages four starts. Points below the dashed line favor joint supervision.',16,ink)
text(30,601,'The two methods used the same frozen controller and the same inputs. Neither predictor selected the executed action.',15,muted)
surface.write_to_png(sys.stdout.buffer if '--stream' in sys.argv else str(Path(__file__).with_name('Figure_D.png')))


