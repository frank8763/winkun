"""Render native grouped scientific plot to stdout using the distribution Cairo."""
import cairo,json,sys,math
d=json.load(sys.stdin)
W,H=1050,628
surface=cairo.ImageSurface(cairo.FORMAT_ARGB32,2*W,2*H)
c=cairo.Context(surface);c.scale(2,2)
ink='#122f45';muted='#476071';light='#d8e2e7';teal='#007b72';blue='#346b94';rust='#b24824'
def rgb(s):c.set_source_rgb(*(int(s[i:i+2],16)/255 for i in (1,3,5)))
def rect(x,y,w,h,k):
    rgb(k);c.rectangle(x,y,w,h);c.fill()
def line(x,y,a,b,k=light,width=1):
    rgb(k);c.set_line_width(width);c.move_to(x,y);c.line_to(a,b);c.stroke()
def label(x,y,v,size=15,k=ink,bold=False,align='left'):
    c.select_font_face('Noto Sans CJK SC',cairo.FONT_SLANT_NORMAL,cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
    c.set_font_size(size);w=c.text_extents(v).x_advance
    x-=w*{'center':.5,'right':1,'left':0}[align]
    assert x>=0 and y<H and x+w<W,(x,y,v,w)
    rgb(k);c.move_to(x,y);c.show_text(v)
rect(0,0,W,H,'#ffffff')
label(36,38,'STUDY D    /    后方布局 35      ·      四个条件共享同一起点布局',15,teal,True)
label(36,85,'实测偏好随速度翻转，两个模型都随横距翻转',29,ink,True)
label(36,121,'每格为小驱动减大驱动的最小净空差。正值偏向减小驱动，负值偏向增大驱动。',17,muted)
line(36,146,1010,146)
cases=d['cases'][140:144]
assert [v['i'] for v in cases]==[140,141,142,143]
for j,(k,title) in enumerate([('truth','实测'),('split','原分人'),('joint','联合监督')]):
    x=94+314*j
    label(x+143,189,title,21,ink,True,'center')
    for u,word in enumerate(['慢','快']):
        label(x+70+u*146,223,word,16,muted,False,'center')
    for i,v in enumerate(cases):
        y=237+109*(i//2);xx=x+146*(i%2)
        if j==0 and i%2==0:label(52,y+58,['远','近'][i//2],18,ink,True,'center')
        value=v['actual_mm'] if not j else v[k]['mm']
        col=teal if value>0 else blue
        rect(xx,y,140,103,'#e3f4ef' if value>0 else '#e6eff9')
        label(xx+12,y+24,'L%d'%v['i'],13,muted,True)
        wrong=value*v['actual_mm']<0
        if wrong:label(xx+127,y+24,'误判',13,rust,True,'right')
        label(xx+70,y+55,'减小' if value>0 else '增大',20,col,True,'center')
        label(xx+70,y+83,f'{value:+.2f} mm',16,ink,False,'center')
line(36,480,1010,480)
label(36,514,'L141 远快与 L142 近慢的排序都判反了',19,rust,True)
label(36,549,'L141 只有增大驱动达到全程 5 cm 的安全标准。L142 三条轨迹都安全，但减小驱动的最小净空更大。',16,ink)
label(36,586,'同一行比较速度，同一列比较横距。该布局为事后选取的失败示例，不能代表总体表现。',15,muted)
surface.write_to_png(sys.stdout.buffer)

