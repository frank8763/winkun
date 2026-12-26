"""Fixed-model decomposition of each of the two observed drive commands."""
import math

import numpy as np
from t996_trace import unpack

MODELS = ('state', 'history')
TERMS = ('direct', 'memory', 'square', 'steering_product')
EPS = 1.e-12
TOL = 1.e-10
EDGES = ((0, 2), (1, 3), (0, 1), (2, 3))


def sigmoid(x):
    return 1. / (1. + np.exp(-x))


def tanh_secant(x, y):
    delta = x-y
    slope = np.divide(np.tanh(delta),delta,where=np.abs(delta)>EPS,out=np.ones_like(delta))
    return (1.-np.tanh(x)*np.tanh(y))*slope


def vector(params, packets, actions, mode):
    enc_weight, enc_bias, wi, wh, bi, bh, first, bias, last, final_bias = params
    encoded = np.tanh(packets@enc_weight.T+enc_bias)
    h = np.zeros((len(packets),24))
    for frame in range(6):
        ir, iz, inn = np.split(encoded[:,frame]@wi.T+bi,3,-1)
        hr, hz, hn = np.split(h@wh.T+bh,3,-1)
        candidate = np.tanh(inn+sigmoid(ir+hr)*hn)
        h = candidate+sigmoid(iz+hz)*(h-candidate)
        if frame==3:
            earlier = h
    state = h if mode=='state' else (h-earlier)/.4
    drive, steer = actions[:,:,:1], actions[:,:,1:]
    assert np.array_equal(steer[:,0],steer[:,1]) and np.all(drive[:,0]<drive[:,1])
    repeated = np.broadcast_to(h[:,None,:],(len(h),2,24))
    features = np.concatenate((repeated,actions,state[:,None,:]*drive,repeated*steer,
                               drive**2,drive*steer,steer**2),-1)
    pre = features@first.T+bias
    logits = (np.tanh(pre)@last.T+final_bias)[...,0]
    hidden_slope = tanh_secant(pre[:,0],pre[:,1])
    output_slope = .25*tanh_secant(.5*logits[:,0],.5*logits[:,1])
    multipliers = output_slope[:,None]*hidden_slope*last
    d, s = drive[:,:,0],steer[:,0,0]
    difference = d[:,0]-d[:,1]
    terms = np.stack((np.broadcast_to(first[:,24],multipliers.shape),state@first[:,26:50].T,
                      d.sum(1)[:,None]*first[:,74],s[:,None]*first[:,75]),1)
    attribution = difference[:,None]*np.sum(multipliers[:,None,:]*terms,axis=-1)
    return sigmoid(logits), attribution


def scalar(params, packets, actions, mode, device):
    import torch
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        modules = [torch.nn.Linear(59,32),torch.nn.GRUCell(32,24),
                   torch.nn.Linear(77,16),torch.nn.Linear(16,1)]
        modules = [m.double().to(device) for m in modules]
        for param, value in zip((p for m in modules for p in m.parameters()),params,strict=True):
            param.copy_(torch.as_tensor(value,device=device))
        encoder, cell, hidden, output = modules
        x = torch.as_tensor(packets,device=device)
        actions_t = torch.as_tensor(actions,device=device)
        recurrent = []
        h = None
        for frame in range(6):
            h = cell(encoder(x[:,frame]).tanh(),h)
            recurrent.append(h)
        interaction = h if mode=='state' else 2.5*(recurrent[-1]-recurrent[3])
        command_features = []
        for command in actions_t.unbind(1):
            d,s = command.split(1,1)
            command_features.append(torch.column_stack((h,command,interaction*d,h*s,d*d,d*s,s*s)))
        feat = torch.stack(command_features,1)
        pre = hidden(feat)
        logits = output(pre.tanh()).squeeze(-1)
        prob = logits.sigmoid()
        diffs = (feat[:,0]-feat[:,1]).cpu().numpy()
        pre, logits, prob = [x.cpu().numpy() for x in (pre,logits,prob)]

    def ratio(a,b,factor):
        x,y = factor*a,factor*b
        delta = x-y
        if abs(delta)<=EPS:
            return 1.-math.tanh(.5*(x+y))**2
        if abs(delta)>1.e-4:
            return (math.tanh(x)-math.tanh(y))/delta
        return (1.-math.tanh(x)*math.tanh(y))*math.tanh(delta)/delta

    attribution = []
    for i,diff in enumerate(diffs):
        assert np.count_nonzero(diff[:24])==np.count_nonzero(diff[50:74])==0
        assert diff[25]==diff[76]==0.
        a,b = logits[i]
        multiplier = .25*ratio(a,b,.5)
        paths = []
        for j,(a,b) in enumerate(pre[i].T):
            slope = ratio(a,b,1.)
            paths.append(multiplier*slope*params[-2][0,j])
        attribution.append([math.fsum(paths[j]*math.fsum(params[-4][j,k]*diff[k] for k in group)
                           for j in range(16)) for group in ((24,),range(26,50),(74,),(75,))])
    return prob, np.array(attribution)


def summarize(p, rows, columns, candidates):
    def signs(x):
        return np.sign(np.where(abs(x)>EPS,x,0))
    def rms(x):
        return float(np.sqrt(np.mean(np.square(x))))
    reverse = np.array([tuple(4*(e//4)+z for z in EDGES[e%4]) for e in p['coverage']['reverse_edges']])
    same = np.array([tuple(4*(e//4)+z for z in EDGES[e%4]) for e in p['coverage']['same_edges']])
    truth = np.array([r['cost'][0]-r['cost'][1] for r in rows])
    target = (truth[reverse[:,1]]-truth[reverse[:,0]])/2.
    signed_target = signs(target)
    out = {}
    for name in MODELS:
        pred = candidates[name]
        by = {}
        for label,x in {**dict(zip(TERMS,columns[name].T,strict=True)),'full':pred}.items():
            values = x[reverse]
            change = (values[:,1]-values[:,0])/2.
            correct = signs(x)*signs(truth)==1
            by[label] = dict(reverse_rms=rms(change),physical_rms=rms(target),
                relative_rms=rms(change)/rms(target),reverse_order=int(np.sum(signs(change)*signed_target==1)),
                reverse_both=int(np.sum(correct[reverse].all(1))),same_both=int(np.sum(correct[same].all(1))),
                reverse_n=len(reverse),same_n=len(same),
                offset_rms=rms(values.mean(1)))
        assert by['full']['reverse_both']==p['metrics'][name]['reverse']['correct']
        assert by['full']['same_both']==p['metrics'][name]['same']['correct']
        ids = p['safety'][name]['flip_low']['ids']
        out[name] = dict(terms=by,only_low_n=len(ids),only_low=int(sum(pred[i]<-EPS for i in ids)),
                         only_low_interaction=int(sum(columns[name][i,1]<-EPS for i in ids)))
        assert out[name]['only_low']==p['safety'][name]['flip_low']['correct']
    d = out['history']['terms']['memory']
    test = 3*d['reverse_order']>=2*d['reverse_n'] and d['relative_rms']>=.5 and out['history']['only_low_interaction']>=4
    return out, bool(test)


def compute(rows, prediction, cold, guard, device):
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    pdict = {arm:prediction['prediction'][i] for i,arm in enumerate(prediction['arms'])}
    inputs = np.stack([r['x'] for r in rows]).astype(np.float64)
    packets = np.concatenate((1-inputs[:,:,:48],inputs[:,:,48:57],inputs[:,:,117:119]),-1)
    actions = np.array([r['a'] for r in rows],dtype=np.float64)
    result = {}
    summaries = {}
    reconstructed = np.zeros(192,dtype=int)
    for mode in MODELS:
        outputs = np.full((192,2),np.nan)
        pieces = np.full((192,4),np.nan)
        index = prediction['models'].index(mode)
        for f,fold in enumerate(prediction['folds']):
            guard()
            assert f==fold['fold']
            hold = np.array(fold['test'])
            assert np.array_equal(hold,np.flatnonzero(np.arange(192)//4%6==f))
            pars = unpack(prediction['final'][f*len(prediction['models'])+index])
            args = (pars,packets[hold],actions[hold],mode)
            y,z = scalar(*args,device) if cold else vector(*args)
            outputs[hold],pieces[hold] = y,z
            reconstructed[hold]+=1
        reconstruct = pieces.sum(1)
        expectation = np.asarray(pdict[mode])
        np.testing.assert_allclose(outputs,prediction['endpoints'][index],atol=TOL,rtol=0.)
        np.testing.assert_allclose(reconstruct,expectation,atol=TOL,rtol=0.)
        assert np.array_equal(np.abs(reconstruct)>EPS,np.abs(expectation)>EPS)
        assert np.all(reconstruct[np.abs(expectation)>EPS]*expectation[np.abs(expectation)>EPS]>0)
        result[mode] = pieces
        summaries[mode] = outputs.tolist()
    assert np.all(reconstructed==2)
    report,offset_supported = summarize(prediction,rows,result,pdict)
    return dict(terms={k:v.tolist() for k,v in result.items()},outputs=summaries,summary=report,
                offset_supported=offset_supported,models=list(MODELS),components=list(TERMS),
                prefixes=int(reconstructed.sum()),predictions=int(2*reconstructed.sum()),device=device,
                physical=0,optimizer_steps=0,actor_updates=0,missing=0)


def compare(a,b):
    error = 0.
    for field in ('terms','outputs'):
        for k in MODELS:
            u,v = [np.asarray(x[field][k]) for x in (a,b)]
            np.testing.assert_allclose(u,v,atol=TOL,rtol=0.)
            error=max(error,float(np.abs(u-v).max()))
    for k in a.keys()-{'terms','outputs','summary','device'}:
        assert a[k]==b[k],k
    for arm in MODELS:
        for key,values in a['summary'][arm].items():
            other = b['summary'][arm][key]
            if key!='terms':
                assert values==other
                continue
            for term,stats in values.items():
                for name,value in stats.items():
                    if type(value)==int:
                        assert value==other[term][name]
                    else:
                        assert abs(value-other[term][name])<=TOL
    return error
