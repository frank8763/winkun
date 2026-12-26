from t1204_register import *
from fractions import Fraction as F
def solve(items):
    edges={};signs={};bad=[]
    for k,(a,b,strict) in sorted(items.items()):
        d=b-a
        signs[k]=[(a>0)-(a<0),(d>0)-(d<0),strict]
        if not d:
            if a<0 or (strict and not a):bad.append(k)
            continue
        side='lower' if d>0 else 'upper'
        x=-a/d
        if side not in edges or (x>edges[side][0] if d>0 else x<edges[side][0]) or (x==edges[side][0] and strict and not edges[side][1]):
            edges[side]=(x,strict,k)
    def ok(box):
        if bad:return False
        l=edges.get('lower',(float('-inf'),False,''));h=edges.get('upper',(float('inf'),False,''))
        if box:
            if l[0]<0:l=(F(0),False,'')
            if h[0]>1:h=(F(1),False,'')
        return bool(l[0]<h[0] or l[0]==h[0] and not (l[1] or h[1]))
    limits={s:[k,st,float(x),str(x),list(map(float,items[k][:2]))] for s,(x,st,k) in edges.items()}
    return dict(signs=signs,constant_fail=bad,limits=limits,real=ok(False),box=ok(True))
def run(out):
    assert load(out/'CHECK.json')['status']=='SEALED'
    assert solve({'l':(F(0),F(1),False),'u':(F(0),F(-1),False)})['box']
    assert not solve({'l':(F(0),F(1),True),'u':(F(0),F(-1),False)})['real']
    assert not solve({'c':(F(0),F(0),True)})['real']
    v={k:list(map(F,x)) for k,x in load(out/'COLD_VIEW.json')['findings'].items()}
    ids=load(U/'INDEPENDENT.json')['findings'].keys()
    pos,neg=map(set,zip(*(key.split('|') for key in ids)))
    assert len(pos)==5 and len(neg)==775 and not pos&neg and len(ids)==3875
    zero={k:(v[k][0],v[k][1],False) for k in pos}
    zero.update({k:(-v[k][0],-v[k][1],True) for k in neg})
    pairs={a+'|'+b:(v[a][0]-v[b][0],v[a][1]-v[b][1],True) for a in pos for b in neg}
    assert pairs.keys()==ids
    return dict(origin=solve(zero),ordered=solve(pairs))
if __name__=='__main__':
    role=os.environ['STAGE_ROLE'];out=start(role)
    if role=='COLD_VIEW':
        v=load(U/'COLD_VIEW.json')['findings']
        data={k:[x[2][2],x[2][1]] for k,x in v.items()}
    else:data=run(out)
    finish(out,role,'COLD',findings=data)
