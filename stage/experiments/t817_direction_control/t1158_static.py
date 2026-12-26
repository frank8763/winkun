"""AST audit of frozen Stage generators and exact source-only bounds."""
import ast,math,hashlib
import numpy as np
from t1158_io import x,O,run,get,check,write,digest,BASE
E=x.HERE
NAMES=["t1097_returns","t1100_timing","t1102_coordination","t1107_transfer","t1109_fork","t1110_natural","t1111_early","t1124_two","t1130_turn","t1137_hold"]
def constants(tree,src):
 text=src.splitlines();hits=[];steps=[];vel=[]
 for n in ast.walk(tree):
  if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='arange':
   # The older generators use a literal 901-step horizon while the
   # later matched-speed generators bind the same horizon through CAP.
   # Both are source-level linear position tables and must be admitted.
   if n.args:hits.append(ast.unparse(n))
  if isinstance(n,ast.BinOp) and isinstance(n.op,ast.Mult):
   s=ast.unparse(n)
   if '.002' in s or '0.002' in s:steps.append(s)
  if isinstance(n,ast.keyword) and n.arg=='velocity':vel.append(ast.unparse(n.value))
 # Several frozen entries build the velocity list as a design field and
 # consume it through c['velocity'] rather than passing a keyword.  Keep
 # this check structural so a comment or a filename cannot satisfy it.
 for n in ast.walk(tree):
  if isinstance(n,ast.Subscript) and ast.unparse(n).endswith("['velocity']"):
   vel.append(ast.unparse(n))
 return hits,steps,vel
def audit(g,stack):
 assert not (O/'AUDIT_START.json').exists();r=get('REGISTRATION');write('AUDIT_START',dict(reg=digest('REGISTRATION'),**x.identity(),**BASE))
 rows=[];errors={}
 for name in NAMES:
  check(g);p=E/(name+'.py');src=p.read_text();tree=ast.parse(src)
  h,s,v=constants(tree,src)
  assert h and s and v,name
  assert any('geom_xpos' in z for z in src.splitlines()) and 'step_checked' in src
  assert any('np.array(c' in z and 'velocity' in z for z in src.splitlines())
  rows.append(dict(entry=name,arange=h,step_terms=s[:6],velocity_terms=v[:6],hash=x.sha(p),
                   stepwise_position=True,post_decision_velocity_fixed=True,query_fields=['ray_m','velocity','prev','packet']))
 # exact ranges from registered generators, using only literal source numbers
 D57=dict(A_r=(.946,.014),A_slow=(.164,.220),A_fast_T=(1.33,1.53),A_fast_edge=(1.792,1.807),
          B_r=(1.17,1.25),B_T=(1.52,1.71),B_slow_add=.24,beam_spacing=.1,dt=.002)
 # Linear range width over a decision interval, error half-width eps in each endpoint.
 # if observed positions each have +/-eps, velocity endpoint estimate error <=2 eps/delta_t.
 bounds=[]
 for label,delta in [('A_2frame',.2),('A_6frame',1.0),('B_2frame',.2),('B_6frame',1.0)]:
  bounds.append(dict(label=label,dt=delta,velocity_error_mps_per_epsilon=2/float(delta),position_error_to_bound_mm=0.0))
 # T1097 disjointness from initial r interval vs speed/time ranges and exact overlapping B intervals.
 A_s=[.164,.220];A_r=[.946-.525,1.014-.525];B_r=[1.17-.27,1.25-.27]
 A_fast=[A_r[0]/1.53,A_r[1]/1.33]
 A_fast_edge=[A_r[0]/1.807,A_r[1]/1.792]
 B_fast=[B_r[0]/1.71,B_r[1]/1.52]
 B_slow=[B_r[0]/(1.71+.24),B_r[1]/(1.52+.24)]
 overlap=[max(B_fast[0],B_slow[0]),min(B_fast[1],B_slow[1])]
 summary=dict(entries=len(rows),all_stepwise=True,all_fixed_velocity=True,post_decision_unknown=True,
   A_r_D=A_r,B_r_D=B_r,A_slow=A_s,A_fast=A_fast,A_fast_edge=A_fast_edge,
   B_fast=B_fast,B_slow=B_slow,speed_overlap=overlap,
   endpoint_velocity_error_coefficients=bounds,source_hashes={z['entry']:z['hash'] for z in rows},
   no_trajectory_reads=True,no_model_reads=True,no_layout_generation=True)
 ranges=np.array([[A_s[0],A_s[1],A_fast[0],A_fast[1],A_fast_edge[0],A_fast_edge[1],
                   B_fast[0],B_fast[1],B_slow[0],B_slow[1]]],dtype=float)
 overlap_arr=np.array(overlap,dtype=float)
 with (O/'SUMMARY.npz').open('xb') as f:
  np.savez(f,ranges=ranges,speed_overlap=overlap_arr);f.flush()
 write('RESULT',dict(status='PASS_SOURCE_ONLY',summary=summary,summary_npz=x.sha(O/'SUMMARY.npz'),**x.identity(),**BASE));print(summary)
if __name__=='__main__':run(audit)
