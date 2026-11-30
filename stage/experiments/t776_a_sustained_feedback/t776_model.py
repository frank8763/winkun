"""State-triggered A intervention, followed by one of three locked continuations."""
import t776_common as C
import t775_model as P

P.C=C
np,torch,digest=P.np,P.torch,P.digest
read_npz,trace,base_actor=P.read_npz,P.trace,P.base_actor
same_command,input_feature=P.same_command,P.input_feature
A=P.A
Parent=P.Parent


def adaptive_amplitude(observation):
    nearest=float(observation[20:28].min())
    assert 0. <= nearest <= 1.
    return .15*(1.-nearest)


class Continuation:
    def __init__(self,q,delta,spec,arm):
        assert arm in ('short','fixed','feedback')
        self.start=P.Intervention(q,delta,spec,'turn')
        self.arm=arm

    def command(self, base, feature, observation):
        if not self.start.applied:
            return self.start.command(base,feature)
        reference,_,_=self.start.parent.command(base,feature)
        if self.arm=='short':
            return reference,0.,np.zeros(2,np.float64)
        amplitude=(self.start.a if self.arm=='fixed' else adaptive_amplitude(observation))
        actual,residual=P.effect(reference,1.,amplitude,'turn')
        return actual,1.,residual


def qualify(p):
    recovered=P.qualify(p)
    assert recovered==C.read(p['prior_gate']['path'])
    assert C.sha(p['prior_gate']['path'])==p['prior_gate']['sha256']
    assert recovered['zero_gate_and_float32_exact'] and recovered['protected_rows']==84070
    archived=read_npz(p['short_reference']['path'])
    assert same_command(archived['actions'][1],recovered['expected_step_two']['turn'])
    assert adaptive_amplitude(archived['states'][1])==recovered['amplitude']
    # P.qualify checks every zero gate's bitwise return. All continuations
    # take that identical pre-trigger branch, and never arm on a zero change.
    return recovered
