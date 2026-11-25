"""Zero-model/zero-optimizer regression for inherited module-name collisions."""
from pathlib import Path
import importlib.util
HERE=Path(__file__).resolve().parent
for name in ['prepare','fit']:
    spec=importlib.util.spec_from_file_location('t723_check_'+name,HERE/(name+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    assert Path(module.L.__file__).resolve()==HERE/'learning.py',(name,module.L.__file__)
    assert Path(module.L.B.__file__).resolve()==HERE/'t723_base.py'
    assert all(hasattr(module.L,n) for n in ['make','fit','verify_data','export'])
print('T723_IMPORT_REGRESSION_PASS zero_model zero_optimizer zero_native')
