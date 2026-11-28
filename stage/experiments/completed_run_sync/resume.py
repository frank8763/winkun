"""Resume unverified transport only; close and publish partial receipts before fixed stop."""
from pathlib import Path
import json, os, signal, subprocess, time, traceback, urllib.error
import sync as S

original_request = S.request
original_read = S.read
STOP = original_read(S.DOC/'AUTHORIZATION.json')['transport_stop']

def bounded_read(path):
    value = original_read(path)
    if Path(path) == S.DOC/'AUTHORIZATION.json':
        value['transport_stop'] = STOP-90
    return value

def retry_get(method, url, data=None, binary=False):
    for attempt in range(3):
        try:
            return original_request(method,url,data,binary)
        except (urllib.error.URLError,TimeoutError,OSError):
            if method != 'GET' or attempt == 2: raise
            S.guard()
            time.sleep(1+attempt)

def main():
    os.sched_setaffinity(0,{15})
    assert time.time()<STOP-100
    S.read=bounded_read
    S.request=retry_get
    error=None
    try:
        S.main()
    except BaseException:
        error=traceback.format_exc()
        S.save(S.DOC/'RECOVERY2_FAILURE.json',dict(epoch=time.time(),error=error,originals_deleted=0))
    finally:
        signal.alarm(0)
        receipts=[]
        covered=set()
        for p in sorted(S.DOC.glob('batch_*.json')):
            x=original_read(p)
            if x.get('state')=='FULL_REMOTE_READBACK_AND_EVERY_MEMBER_SHA_VERIFIED':
                receipts.append(p.name)
                covered.update(m['path'] for m in x['members'])
        inventory=original_read(S.DOC/'INVENTORY.json')['files']
        plan=original_read(S.DOC/'PLAN.json')
        pending=[x for x in inventory if not x['prior_verified'] and plan['aliases'].get(x['path'],x['path']) not in covered]
        S.save(S.DOC/'PARTIAL_RESTORE_INDEX.json',dict(state='PARTIAL_BACKUP_VERIFIED_REMAINING_EXPLICIT',epoch=time.time(),
            verified_batches=len(receipts),total_batches=plan['batches'],receipts=receipts,
            remaining_files=len(pending),remaining_logical_bytes=sum(x['bytes'] for x in pending),
            remaining_paths=[x['path'] for x in pending],aliases=plan['aliases'],
            original_action_stop=STOP,originals_deleted=0,temporary_disk_archive_bytes=0,
            release='https://github.com/frank8763/winkun/releases/tag/stage-completed-evidence-2026-11-28',
            restore='Use only verified batch receipts; concatenate each ordered part list, verify combined SHA, decode specified encoding and verify member SHA. Uncovered paths remain local and are not claimed backed up.'))
        S.save(S.DOC/'CLOSURE.json',dict(state='PARTIAL' if pending else 'COMPLETE',epoch=time.time(),
            verified_batches=len(receipts),remaining_files=len(pending),error=error,originals_deleted=0))
        files=[str(p.relative_to(S.ROOT)) for p in S.DOC.iterdir() if p.is_file() and p.suffix in ['.json','.md','.py']]
        subprocess.run(['git','add','--',*files],cwd=S.ROOT,check=True,timeout=15)
        changed=subprocess.check_output(['git','diff','--cached','--name-only','--',*files],cwd=S.ROOT,text=True)
        if changed:
            subprocess.run(['git','commit','--only','-m','Preserve verified backup batches and explicit remaining restore inventory','--',*files],cwd=S.ROOT,check=True,timeout=30)
        subprocess.run(['git','-c','pack.threads=1','-c','credential.helper=',
            '-c','credential.helper=!'+str(S.GH)+' auth git-credential','push','origin','main'],cwd=S.ROOT,check=True,timeout=max(1,min(45,int(STOP-time.time()-5))))
        local=subprocess.check_output(['git','rev-parse','HEAD'],cwd=S.ROOT,text=True).strip()
        remote=subprocess.check_output(['git','ls-remote','origin','refs/heads/main'],cwd=S.ROOT,text=True,timeout=15).split()[0]
        assert local==remote
        S.save(S.DOC/'CLOSURE_REMOTE_RECEIPT.json',dict(state='REMOTE_COMMIT_VERIFIED',commit=local,epoch=time.time(),partial=bool(pending)))

if __name__=='__main__':main()
