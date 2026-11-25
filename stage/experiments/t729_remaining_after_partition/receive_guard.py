"""Poll again after a potentially blocking resource guard."""
import time

def receive(self,index):
    started=time.time()
    while not self.pipes[index].poll(.05):
        before_guard=time.time()
        self.guard()
        guard_seconds=time.time()-before_guard
        started+=guard_seconds
        if self.pipes[index].poll(0):break
        if not self.children[index].is_alive():
            raise RuntimeError(f'Native worker exited: index={index} exitcode={self.children[index].exitcode}')
        assert time.time()<self.p['native_stop_epoch']-5,'Original native action deadline'
        assert time.time()-started<300,'Native worker has no response for 300 active receive seconds'
    self.guard()
    value=self.pipes[index].recv()
    if isinstance(value,dict) and value.get('state')=='FAILED':raise RuntimeError(value['error'])
    return value
