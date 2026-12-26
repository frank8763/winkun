"""Read-only inference adapter for the predeclared NN final weights."""
import t928_forecast as net
from t917_learn import fixed,read
train=fixed.RUNS/'t928_trial'
def make(L,theta):
    return net.make(L,dict(theta=theta,noise=[0.,0.],actor=read(train/'learn2/RESULT.json')['NN']['actor'],forecast=read(train/'fit/RESULT.json')['weights']),'NN')
