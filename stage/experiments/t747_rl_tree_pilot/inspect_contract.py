from pathlib import Path
import importlib.util,inspect,json,os
ROOT=Path(__file__).resolve().parents[3]
spec=importlib.util.spec_from_file_location('t747_contract_previous',ROOT/'stage/experiments/t746_behavior_signature_projection/run.py');C=importlib.util.module_from_spec(spec);spec.loader.exec_module(C)
C.M.N.N.G._real_affinity(0,{15})
RNspec=importlib.util.spec_from_file_location('t747_contract_native',ROOT/'stage/experiments/t746_behavior_signature_projection/acquisition_native.py');RN=importlib.util.module_from_spec(RNspec);RNspec.loader.exec_module(RN)
F=RN.F
for name,obj in [('Session.step',F.FieldSession.step),('Session.packet',F.FieldSession.packet),('fullaudit',F.M.audit_full_history),('worker',RN.Base.G.T.worker)]:
 print('CONTRACT',name,inspect.getsourcefile(obj));print(inspect.getsource(obj))
print('NO_MODEL_ARRAY_FORWARD_NATIVE_OPTIMIZER')
