"""Bounded replay and deterministic full-state TD3 accounting."""
from pathlib import Path
import gzip, io
import numpy as np
import torch
import td3_core as Core
import native_actor as Native
import actor_bridge as A
digest=A.digest


class Replay:
    def __init__(self,capacity=65536):
        self.capacity=capacity;self.size=0;self.total=0;self.position=0
        self.arrays={k:np.empty((capacity,n),np.float64) for k,n in
                     [('state',120),('action',2),('reward',1),('next_state',120),('discount',1)]}

    def append(self,a,row,p):
        assert row['complete'] and not row['administrative_censor']
        assert int(a['recovery_first'])==0 and not a['ownership'].any()
        assert a['end_flags'][-1].sum()==1 and not a['end_flags'][:-1].any()
        assert np.array_equal(a['states'][1:],a['next_states'][:-1])
        discounts=p['gamma_native']**a['native_counts'];discounts[-1]=0
        source=dict(state=a['states'],action=a['actions'],reward=a['rewards'][:,None],
                    next_state=a['next_states'],discount=discounts[:,None])
        for i in range(len(a['states'])):
            for k,value in source.items():self.arrays[k][self.position]=value[i]
            self.position=(self.position+1)%self.capacity;self.total+=1;self.size=min(self.size+1,self.capacity)

    def phash(self):
        return digest(dict(position=self.position,size=self.size,total=self.total,
                           arrays={k:v[:self.size] for k,v in self.arrays.items()}))

    def batch(self,obj):
        assert self.size>=128
        ids=torch.randint(self.size,(128,),generator=obj.generator).numpy()
        return tuple(torch.from_numpy(self.arrays[k][ids].copy()) for k in
                     ['state','action','reward','next_state','discount'])


def make(p):
    return Core.Learner(p['input_mean'],p['input_scale'],p['seed'],p['actor_lr'],p['critic_lr'],p['actor_start_after_critic'])


def snapshot(obj,replay):
    return dict(learner=obj.state(),replay_hash=replay.phash(),
                replay_total=replay.total,replay_size=replay.size)


def write(path,state):
    stream=io.BytesIO();torch.save(state,stream);blob=gzip.compress(stream.getvalue(),mtime=0)
    assert len(blob)<4*2**20
    with Path(path).open('xb') as file:file.write(blob)
    return dict(path=str(path),sha256=Native.sha(path),state_hash=digest(state))


def read(row):
    assert Native.sha(row['path'])==row['sha256']
    state=torch.load(io.BytesIO(gzip.decompress(Path(row['path']).read_bytes())),map_location='cpu',weights_only=False)
    assert digest(state)==row['state_hash'];return state


def restore(obj,replay,state):
    assert state['replay_hash']==replay.phash() and state['replay_total']==replay.total
    obj.load(state['learner'])


def fit(obj,replay,guard,event):
    trace=[];before_actor=obj.actor_steps;before_critic=obj.critic_steps
    for i in range(128):
        guard();batch=replay.batch(obj);trace.append(obj.update(batch,guard,event))
    return dict(trace=trace,Actor_Adam=obj.actor_steps-before_actor,Critic_Adam=obj.critic_steps-before_critic,replay_size=replay.size,
                replay_total=replay.total,full_network=True,train_GRU=False)


def export(obj,p,path):
    return Native.export(obj.actor,p,path,digest)
