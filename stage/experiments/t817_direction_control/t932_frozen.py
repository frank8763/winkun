"""Deploy only the predeclared second-round safeNN gains."""
import t931_pool as pool
from t917_learn import fixed,read
train=fixed.RUNS/'t931_refresh'
def make(L,theta):
    prior=fixed.RUNS/'t928_trial'
    return pool.make(L,dict(theta=theta,refresh=True,cv=False,
        gain=read(train/'round2/RESULT.json')['update']['safeNN']['gain'],
        forecast=read(prior/'fit/RESULT.json')['weights'],
        actor=read(prior/'learn2/RESULT.json')['NN']['actor']))
