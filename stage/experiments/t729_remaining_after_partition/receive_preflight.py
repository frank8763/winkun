"""Exercise the real inherited receive method with a deterministic fake clock."""
from pathlib import Path
import ast,types,json
import receive_guard

ROOT=Path(__file__).resolve().parents[3]

class Clock:
    def __init__(self):self.now=0
    def time(self):return self.now

class Pipe:
    def __init__(self,clock,ready_at):self.clock=clock;self.ready_at=ready_at
    def poll(self,seconds):self.clock.now+=seconds;return self.clock.now>=self.ready_at
    def recv(self):return {'state':'READY'}

def probe(function,guard_delay=301,ready_at=301,alive=True,deadline=1000):
    clock=Clock();pipe=Pipe(clock,ready_at)
    def guard():
        clock.now+=guard_delay
        assert clock.now<deadline,'Original action deadline'
    owner=types.SimpleNamespace(pipes=[pipe],children=[types.SimpleNamespace(is_alive=lambda:alive,exitcode=7)],guard=guard,p={'native_stop_epoch':deadline})
    function.__globals__['time']=clock
    try:return function(owner,0)
    except BaseException as error:return type(error).__name__+':'+str(error)

def main():
    tree=ast.parse((ROOT/'stage/experiments/t636_joint_best_reproduction/t636_runtime.py').read_text());pool=next(node for node in tree.body if isinstance(node,ast.ClassDef) and node.name=='Pool');method=next(node for node in pool.body if isinstance(node,ast.FunctionDef) and node.name=='receive');namespace={};exec(compile(ast.Module(body=[method],type_ignores=[]),'<original_receive>','exec'),namespace)
    red=probe(namespace['receive']);assert 'Native worker died/stalled' in red
    original_time=receive_guard.time
    try:
        green=probe(receive_guard.receive);assert green=={'state':'READY'}
        dead=probe(receive_guard.receive,0,999,False);assert 'worker exited' in dead
        deadline=probe(receive_guard.receive,301,301,True,200);assert 'Original action deadline' in deadline
        stall=probe(receive_guard.receive,0,9999,True,10000);assert '300 active receive seconds' in stall
    finally:receive_guard.time=original_time
    result=dict(state='RED_GREEN_PASS',old_red=red,new_ready_after_resource_guard=green,dead_worker_rejected=dead,absolute_deadline_rejected=deadline,active_stall_rejected=stall,new_native=0,new_optimizer=0,new_model_forward=0,historical_root_cause_proven=False)
    print(json.dumps(result))
    return result

if __name__=='__main__':main()
