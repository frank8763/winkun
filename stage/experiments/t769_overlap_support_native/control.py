"""One fixed daytime deadline; only exact T769 units/invocations are owned."""
import subprocess,time
import t769_common as C


def main():
    a=C.read(C.DOC/'AUTHORIZATION.json')
    while time.time()<a['absolute_all_stop']:
        time.sleep(min(10,a['absolute_all_stop']-time.time()))
    for mode in ['main','audit','transport']:
        unit=a['units'][mode]
        text=subprocess.check_output(['systemctl','--user','show',unit,'-pMainPID','-pInvocationID'],text=True)
        state=dict(x.split('=',1) for x in text.splitlines() if '=' in x)
        if state['MainPID']=='0':continue
        identity=C.read(C.DOC/f'ACTUAL_{mode.upper()}_LAUNCH.json')
        assert state['InvocationID']==identity['InvocationID']
        subprocess.run(['systemctl','--user','stop',unit],check=True)
    C.save(C.DOC/'DEADLINE_REACHED.json',dict(epoch=time.time(),exact_owned_invocations_stopped=True))


if __name__=='__main__':main()
