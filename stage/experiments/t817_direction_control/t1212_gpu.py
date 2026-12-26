import json,math

def compare(cold,main):
 assert cold.keys()==main.keys()
 def rec(a,b):
  if isinstance(a,dict): assert a.keys()==b.keys(); [rec(a[k],b[k]) for k in a]
  elif isinstance(a,list): assert len(a)==len(b); [rec(x,y) for x,y in zip(a,b)]
  elif isinstance(a,float): assert abs(a-b)<=1e-9
  else: assert a==b
 rec(cold,main);return {'equal':True,'tolerance':1e-9}
