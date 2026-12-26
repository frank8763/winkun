from t1178_control import *
from t1189_restore import check,O,RH
def seal(out, report, entry, expected, expected_result):
    """Use an immutable excerpt in the ledger. The status page changes by prepending."""
    signal.signal(signal.SIGALRM,timeout)
    signal.alarm(150)
    with locked():
        res=health()
        assert out==O and RH==expected
        check();ext=load(O/'CONTINUATION.json')['extra']
        assert sha(O/'CONTINUATION.json')==load(O/'CLOSEOUT.json')['continuation']
        verify(ext)
        assert load(O/'CLOSEOUT.json')['attempts']==dict(COLD5=1,MAIN5=1,COLD6=1,MAIN6=1,MAIN=1,INDEPENDENT=1,RESULT=1,METADATA_RESTORE=1)
        assert not (out/'RECEIPT.sha256').exists()
        r=load(out/'REGISTRATION.json')
        c=load(out/'CLOSEOUT.json')
        assert c['registration']==sha(out/'REGISTRATION.json')==expected and sha(out/'RESULT.json')==expected_result
        assert sha(S)==r['prior_status']
        verify(r['pins'])
        verify(c['completed'])
        retire(r['retired']+[(r['pid'],r['ticks'])]+[(load(ROOT/p)['pid'],load(ROOT/p)['ticks']) for p in c['completed'] if p.endswith('.json')])
        old=S.read_bytes()
        put(out/'STATUS_ENTRY.md',entry)
        put(out/'REPORT.md',report)
        payload=sorted(set([p for p in out.iterdir() if p.is_file()]+[ROOT/p for p in r['pins']]+[ROOT/p for p in ext]))
        ledger={rel(p):sha(p) for p in payload}
        put(out/'SHA256.txt',''.join(h+'  '+s+'\n' for s,h in ledger.items()))
        verify(ledger)
        tmp=S.with_name('.'+r['task']+'.status.pending')
        merged=entry.encode()+old
        assert bytes_used(out)+len(merged)+2**20 < r['max_bytes']
        assert sha(S)==r['prior_status'] and not tmp.exists()
        with tmp.open('xb') as f:
            f.write(merged)
            f.flush()
            os.fsync(f.fileno())
        assert tmp.read_bytes()==merged and S.read_bytes()==old
        os.replace(tmp,S)
        assert S.read_bytes()==merged
        put(out/'LOCAL_READBACK.json',dict(**BASE,**res,items=len(ledger),all_sha256_equal=True,
            input_pins=len(r['pins']),continuation_pins=len(ext),status_before=r['prior_status'],status_after=sha(S),
            previous_status_exact_suffix=True,sha256_list=sha(out/'SHA256.txt'),result=expected_result))
        names=['SHA256.txt','LOCAL_READBACK.json']
        put(out/'RECEIPT.sha256',''.join(sha(out/n)+'  '+rel(out/n)+'\n' for n in names))
        for p in [out/'RECEIPT.sha256',out/'SHA256.txt']:
            verify({s[66:]:s[:64] for s in p.read_text().splitlines()})
        assert bytes_used(out)+len(merged)<r['max_bytes']
        print('SEALED',len(ledger),bytes_used(out),sha(out/'RECEIPT.sha256'),sha(S))
    signal.alarm(0)
