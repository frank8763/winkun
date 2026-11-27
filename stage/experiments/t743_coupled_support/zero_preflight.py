"""One bounded real geometry admission; no actor or coefficient fitting."""
from pathlib import Path
import gzip,io,json,time,hashlib,os,fcntl,traceback
import kernel_system as S
torch=S.torch
ROOT=Path(__file__).resolve().parents[3]
DOC=ROOT/'stage/docs/day_20261127/t743'
OUT=ROOT/'stage/runs/t743_coupled_support/preparation'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def main():
    started=time.time();p=json.loads((DOC/'PREPARATION_BOUND.json').read_text())
    assert not (OUT/'STARTED.json').exists()
    save(OUT/'STARTED.json',dict(pid=os.getpid(),epoch=started))
    lock=(ROOT/'stage/runs/.stage_writer.lock').open('a+b');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    assert os.sched_getaffinity(0)=={15}
    def guard():assert time.time()<p['absolute_stop']
    for row in p['inputs']:assert sha(row['path'])==row['sha256']
    data=torch.load(io.BytesIO(gzip.decompress(Path(p['inputs'][0]['path']).read_bytes())),map_location='cpu',weights_only=False)
    model=torch.load(io.BytesIO(gzip.decompress(Path(p['inputs'][1]['path']).read_bytes())),map_location='cpu',weights_only=False)
    state=model['joint_state']['actor'];matrix=state['projection'];chunks=[]
    for start in range(0,len(data['x']),128):
        guard();chunks.append(torch.stack([torch.stack([(row*matrix[:,j]).sum() for j in range(8)]) for row in data['x'][start:start+128]]))
    z=torch.cat(chunks);old=z[data['groups']<403];centers=z[data['groups']>=403]
    assert torch.equal(centers,state['projected_centers'])
    nearest=torch.full((len(centers),),float('inf'),dtype=torch.float64)
    for start in range(0,len(old),128):
        guard();nearest=torch.minimum(nearest,((centers[:,None]-old[start:start+128])**2).sum(-1).min(-1).values)
    radii=S.fixed_rule(nearest);K=S.source_matrix(centers,radii.double());guard()
    condition=float(torch.linalg.cond(K));guard()
    result=dict(state='PASS' if condition<=1e10 else 'NOT_ADMITTED',condition_number=condition,
        condition_limit=1e10,finite=bool(torch.isfinite(K).all()),dimension=len(K),
        changed_radii=int((radii!=state['projected_radii']).sum()),new_coefficients_computed=False,
        real_actor_loaded=False,model_forwards=0,Actor=0,Value=0,gradients=0,optimizer=0,native=0,
        elapsed_seconds=time.time()-started)
    for row in p['inputs']:assert sha(row['path'])==row['sha256']
    save(DOC/'ZERO_UPDATE_REAL_GEOMETRY.json',result);save(OUT/'RESULT.json',result)
    print(json.dumps(result))

if __name__=='__main__':
    try:main()
    except BaseException:
        save(OUT/'ERROR.json',dict(state='FAILED',error=traceback.format_exc(),originals_preserved=True,epoch=time.time()))
        raise
