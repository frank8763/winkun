"""Minimal CPU binding for the official random-crowd predictor and navigation policy."""
import sys,os,types,random,importlib.util,hashlib
from unittest.mock import patch
from collections import deque
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import t961_source as src
from t905_panel import fixed,read
from t917_learn import guard
ROOT=src.ROOT
BUILD=fixed.RUNS/'t911_rvo_build'
DIMS={'robot_node':(1,1,7),'temporal_edges':(1,1,2),'spatial_edges':(1,20,12),'visible_masks':(1,20),'detected_human_num':(1,1)}

def setup(work):
    guard()
    os.environ['MPLBACKEND']='Agg'
    os.environ['MPLCONFIGDIR']=str(work/'mpl')
    import torch as T,gymnasium as gym
    T.set_num_threads(1);T.set_num_interop_threads(1)
    assert not T.cuda.is_initialized()
    sys.path[:0]=[str(ROOT/'trained_models/GST_predictor_rand'),str(ROOT),str(BUILD)]
    import rvo2
    assert Path(rvo2.__file__)==fixed.ROOT/read(BUILD/'END.json')['binary']
    sys.modules.update({'gym':gym,'gym.envs':gym.envs,'gym.envs.registration':gym.envs.registration})
    # Upstream imports wrapper classes not used by direct, single-env inference.
    class Unused:
        def __init__(self,*args,**kwargs):raise RuntimeError('unused wrapper called')
    for name,attr in [('rl.networks.envs','VecNormalize'),('rl.vec_env.running_mean_std','RunningMeanStd'),('crowd_sim.envs.utils.recorder','Recoder')]:
        mod=types.ModuleType(name);setattr(mod,attr,Unused);sys.modules[name]=mod
    import rl.vec_env
    rl.vec_env.VecEnvWrapper=Unused
    from crowd_sim.envs import CrowdSimPredRealGST
    from rl.networks.model import Policy
    from rl.vec_env.vec_pretext_normalize import VecPretextNormalize
    from gst_updated.scripts.wrapper.crowd_nav_interface_parallel import CrowdNavPredInterfaceMultiEnv
    from gst_updated.src.gumbel_social_transformer.st_model import st_model
    import arguments
    assert Path(arguments.__file__)==ROOT/'trained_models/GST_predictor_rand/arguments.py'
    saved=sys.argv[:]
    try:
        sys.argv[:]=['test.py','--no-cuda']
        args=arguments.get_args()
        spec=importlib.util.spec_from_file_location('liu_config',ROOT/'trained_models/GST_predictor_rand/configs/config.py')
        cfg=importlib.util.module_from_spec(spec);spec.loader.exec_module(cfg)
        config=cfg.Config()
    finally:sys.argv[:]=saved
    assert args.no_cuda and args.seed==425 and args.env_name=='CrowdSimPredRealGST-v0'
    assert config.robot.policy=='selfAttn_merge_srnn' and config.sim.predict_method=='inferred'
    assert config.env.use_wrapper and config.env.test_size==500 and config.env.time_limit==50
    assert config.env.time_step==config.data.pred_timestep==.25 and config.action_space.kinematics=='holonomic'
    assert config.sim.human_num==20 and config.sim.human_num_range==0 and not config.env.record
    assert config.pred.model_dir+'/checkpoint'==src.DIR
    T.manual_seed(425);random.seed(425);np.random.seed(425)
    box=gym.spaces.Box
    def space(*args,**kwargs):
        if kwargs.get('dtype') is np.bool:
            kwargs.update(low=0,high=1)
        return box(*args,**kwargs)
    with patch.object(gym.spaces,'Box',space):
        env=CrowdSimPredRealGST();env.configure(config)
    env.thisSeed=425;env.nenv=1;env.phase='test'
    assert not env.robot.visible and env.robot.radius==.3 and env.robot.v_pref==1.
    nav,gst=src.tensors(T,np,{k:(ROOT/k).read_bytes() for k in src.HASH})
    params=NS(**src.configuration((ROOT/src.ARGS).read_bytes()))
    device=T.device('cpu')
    predictor=CrowdNavPredInterfaceMultiEnv.__new__(CrowdNavPredInterfaceMultiEnv)
    predictor.args=predictor.args_eval=params;predictor.device=device;predictor.nenv=1
    predictor.model=st_model(params,device=device).to(device)
    predictor.model.load_state_dict(gst,strict=True);predictor.model.eval()
    wrapper=VecPretextNormalize.__new__(VecPretextNormalize)
    wrapper.num_envs=1;wrapper.max_human_num=20;wrapper.predictor=predictor
    wrapper.config=config;wrapper.device=device;wrapper.pred_interval=1;wrapper.buffer_len=5;wrapper.args=params
    model=Policy(env.observation_space.spaces,env.action_space,base_kwargs=args,base=config.robot.policy)
    model.load_state_dict(nav,strict=True);model.base.nenv=1;model.eval()
    assert model.base.human_num==20 and not T.cuda.is_initialized()
    guard()
    return NS(T=T,env=env,config=config,policy=model,wrapper=wrapper,rng=T.get_rng_state())

def state(env):
    return np.array([a.get_full_state_list() for a in [env.robot,*env.humans]],dtype='f8')

def arrays(x):
    return {k:np.asarray(x[k],dtype=(bool if k=='visible_masks' else 'f4')).reshape(shape).copy() for k,shape in DIMS.items()}

def start(s):
    T=s.T;w=s.wrapper
    T.set_rng_state(s.rng);random.seed(425)
    w.traj_buffer=deque(list(-T.ones((5,1,20,2))*999),maxlen=5)
    w.mask_buffer=deque(list(T.zeros((5,1,20,1),dtype=T.bool)),maxlen=5)
    w.step_counter=0;w.last_pos=T.zeros(1,20,2)
    s.hidden={'human_node_rnn':T.zeros(1,1,s.policy.base.human_node_rnn_size),
              'human_human_edge_rnn':T.zeros(1,21,s.policy.base.human_human_edge_rnn_size)}
    s.mask=T.zeros(1,1)

def action(s,x):
    T=s.T
    with T.no_grad():
        data={k:T.from_numpy(v.copy()) for k,v in x.items()}
        obs,_=s.wrapper.process_obs_rew(data,np.zeros(1),rews=np.zeros((1,1),dtype='f4'))
        _,u,_,s.hidden=s.policy.act(obs,s.hidden,s.mask,deterministic=True)
        s.mask.fill_(1.)
    assert u.shape==(1,2) and T.isfinite(u).all() and T.isfinite(obs['spatial_edges']).all()
    return u[0].numpy().copy(),obs['spatial_edges'][0].numpy().copy()

def first(s,i):
    start(s)
    obs=s.env.reset(phase='test',test_case=i)
    assert s.env.rand_seed==1425+i and len(s.env.humans)==20 and s.env.global_time==0
    x=arrays(obs);u,edge=action(s,x)
    digest=lambda v:hashlib.sha256(v.tobytes()).hexdigest()
    return dict(seed=int(s.env.rand_seed),state=digest(state(s.env)),first=u.tolist(),edge=digest(edge)),x,u,edge
