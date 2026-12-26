"""Single T934 safety actor. No critic or zero-shot choice among controls."""
import t934_value as value
from t917_learn import fixed,read
train=fixed.RUNS/'t934_trial'
def make(L,theta):return value.make(L,theta,read(train/'fit/RESULT.json')['safety'])
