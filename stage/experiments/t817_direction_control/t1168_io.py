"""Shared provenance and exclusive admission only."""
import os,time,json
import t1162_control as ctl
from t1162_control import start,finish,load,E,R,D,ROOT,sha,rel,launch
original=ctl.health
def health():
    until=time.monotonic()+25
    while True:
        try:return original()
        except RuntimeError as e:
            if str(e)!='Other research line overlaps Stage physical cores' or time.monotonic()>until:raise
            time.sleep(.4)
ctl.health=health
C=R/'t1167_train_capture'
M=R/'t1098_readout/preflight/manifest.jsonl'
RAD=.0618029965255788
def read(split):
    word=('"split":"'+split+'"').encode()
    assert split in ('TRAIN','DEVELOPMENT')
    with M.open('rb') as fp:
        for line in fp:
            if word in line:
                z=json.loads(line)
                assert z['split']==split
                yield z
