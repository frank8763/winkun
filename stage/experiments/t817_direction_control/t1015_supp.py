"""Assemble a self-contained, derived-data S3. No controller, scene origins or personal paths."""
import io,json,os,subprocess,zipfile,hashlib,tempfile,sys
from pathlib import Path
import numpy as np
from t1015_trial import R,E,D,OUT,AUTH,REPORT,read,feat,mlp,fixed,guard,frozen,joint
W=E/'paper_20261216/supplement'
def encode(x):return json.dumps(x,separators=(',',':'),allow_nan=False).encode()
def make(dest,check,note):
    guard()
    trial=read(OUT/'estimate/RESULT.json')
    data=trial['summary']
    physical=read(feat.RAW/'score/RESULT.json')
    auth=read(D/'T1014_TIMING_AUTHORIZATION.json')
    cards=auth['cards']
    rows={q['index']:q for k in range(16) for q in read(OUT/'raw'/f'slot{k}/RESULT.json')['rows']}
    traj={(q['key'],q['arm']):q for q in physical['rows']}
    starts=[]
    for i in range(192):
        r=rows[i];k=r['key'];card=cards[k]
        record={j:r[j] for j in ['index','safe','center','prefix','gaps','speed_windows']}
        record.update(x=r['feature'],scan=r['pack'],actions=r['commands'],hit=r['ids'],delta=trial['truth'][i],
            pred={name:p[i] for name,p in trial['prediction'].items() if name!='T998'},
            conditions=[[abs(card['pose'][1]-card['org'][j][1])-.219,abs(card['paths'][j][1][2])] for j in range(2)],
            arms=[{key:traj[k,arm][key] for key in ('outcome','clear','gap','steps','contact')} for arm in ('center','drive_a','drive_b')])
        starts.append(record)
    audit=read(R/'t1013_joint/AUDIT.json')
    development={k:audit[k] for k in ('dev','truth','split','joint')}
    backup={}
    if any(q['x'] is None for q in starts):
        for mode in trial['raw']:
            backup[mode]=trial['raw'][mode][next(q['index'] for q in starts if q['x'] is None)]
    supplied=dict(starts=starts,summary=data['start']['all'],sides=data['sides'],fallback=backup,
            patterns=check['patterns'],role_check=check['role_check'],eligibility=data['gate'],original=check['baseline'],original_legacy=data['baseline_gate'],original_contrasts=check['base_ci'],bounds=check['bounds'],direction_errors=check['errors'],comparisons=check['comparisons'])
    files={'study_D.json':encode(supplied),'development_checks.json':encode(development),
        'ridge.json':(W/'frozen.json').read_bytes(),'direct.json':mlp.WEIGHTS.read_bytes(),
        'scan_features.py':(W/'scan_features.py').read_bytes(),'verify.py':(E/'t1015_verify.py').read_bytes(),
        'development.json':(W/'development.json').read_bytes(),'joint.json':joint.WEIGHTS.read_bytes(),
        'objective.py':(E/'t1015_objective.py').read_bytes(),'Study_D.md':note.replace('T1015_FIGURE_D.png','Figure_D.png').encode(),'README.md':README.encode()}
    files['plot.py']=(E/'t1015_plot.py').read_bytes()
    files['Figure_D.png']=subprocess.check_output(['/usr/bin/python3','-B',str(E/'t1015_plot.py'),'--stream'],input=files['study_D.json'])
    with tempfile.TemporaryDirectory(dir=dest) as td:
        root=Path(td)
        for key,value in files.items():(root/key).write_bytes(value)
        def run():
            guard()
            return subprocess.check_output([sys.executable,'-B','verify.py'],cwd=root,timeout=150)
        files['expected.txt']=run()
        files['SHA256SUMS']=''.join(f'{hashlib.sha256(x).hexdigest()}  {k}\n' for k,x in sorted(files.items())).encode()
        out=io.BytesIO()
        with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            for k,x in sorted(files.items()):z.writestr(k,x)
        with zipfile.ZipFile(io.BytesIO(out.getvalue())) as z:
            assert z.testzip() is None and set(z.namelist())==set(files)
            for k,x in files.items():
                assert z.read(k)==x
            z.extractall(root)
        assert run()==files['expected.txt']
    return out.getvalue(),files['expected.txt']
README="""# Supplement S3. Joint clearance and ranking supervision

This supplement tests a fixed change in the loss on a fresh panel with the same design as Study C. See Study_D.md for results. Execute python -B verify.py with NumPy and assertions enabled in the extracted folder. Expected output is in expected.txt. The script checks the file list, recomputes features from observations, checks predictions for the seven compared models, and reports endpoints, grouped intervals and support. The historical recurrent model in some summary fields is outside this derived-data check. No simulator, controller, training or network connection is required. Very small numerical variation is possible.

## Design

Study D has 48 independent starting layouts drawn within the same local simulation family. The changing pedestrian is in front in even-numbered layouts and behind in odd-numbered layouts, using zero-based indices. The other pedestrian stays on an identical trajectory. Each layout consists of far/slow, far/fast, near/slow and near/fast in that order. Far minus near is 0.05 m in front and 0.07 m behind at 1 s. Fast minus slow is 0.040 and 0.046 m/s, respectively. Initial lateral distances include a 0.219 m offset. Speed towards the axis is 0.438 minus the stated speed for the first 0.5 s and the stated speed through 12 s. Initial and decision-time positions therefore coincide across the speed factor. A geometric crossing time does not specify the time of contact.

Use within-layout indices (0,1) and (2,3) for speed at fixed distance, (0,2) and (1,3) for distance at fixed speed, and (1,2) for the separate conflict comparison. The farther pedestrian in the last comparison crosses the initial axis earlier. Count this diagonal separately. Layouts, starts and pairs have different denominators. Only the four primary edges per layout enter pooled reversal and retention metrics.

The vehicle at each start is identical across its three branches through 1 s. The intervention subtracts or adds 0.4 to the pre-tanh drive for 0.2 s at unchanged steering. The frozen recurrent controller then resumes. With g the minimum pedestrian clearance from the intervention onward in metres, cost is clip(1 - g/0.1, 0, 1). Contact sets the contacted person's gap to zero. Delta is smaller cost minus larger cost. Negative favors smaller drive. Safe arrival requires arrival and at least 0.05 m clearance throughout. A direction is eligible when the prefix minimum reaches 0.05 m and the absolute measured delta reaches 0.01. Predictions within ±1e-12 of zero are ties and receive no credit. Regression keeps all starts. An eligible pair requires both endpoints to be eligible. The signs of measured deltas distinguish reversals from same-direction pairs.

## Figure D\n\nFigure_D.png compares paired layout errors and reversal scores. To redraw it, run python -B plot.py with Pycairo and Liberation Sans installed. The figure uses only the supplied Study D records. The diagonal comparison is displayed separately.\n\n## Files

study_D.json contains starts, summaries, pair descriptors and prespecified checks. A start records scan (six observations), actions (smaller and larger drive, each paired with steering), x (the 21 reconstructed inputs), gaps (action by person), safe (smaller, larger), center (nominal safe), speed_windows (nominal, smaller, larger path speeds before and after the pulse), arms (same order, whole-trajectory minima for all three cylinders), and conditions (front then rear, each with distance in metres and speed in m/s). hit contains simulated beam IDs for diagnostics. Neither conditions nor IDs enter prediction. A change in that person's beam membership at any interior observation from 0.2 through 0.8 s counts as a switch. The first 48 channels of scan store one minus range divided by 6 m across a 270-degree aperture. The sensor sits 0.48 m forward of the vehicle reference. See scan_features.py for all coordinates. Circle fitting assumes rigid cylinders and lateral crossings.

ridge.json stores the five original quadratic estimators. direct.json stores the frozen piecewise-linear ensemble. Both use the same 21 inputs with training-only location and scale statistics and clipping at ±4. The ensemble maps these to a single standardised contrast using two 64-unit ReLU layers with biases and a linear output. The six parameter arrays alternate matrices and bias rows with an outer index for the eight members. Predictions are averaged, unstandardised and clipped to ±1. All eight initialisations were retained. Six grouped folds and one final full-data fit used only the three earlier development batches. Within each batch, fold equals layout index modulo six. The objective per member is mean squared error on the standardised target plus 0.0001 times the sum of squared weights excluding biases. Adam used 600 full-batch steps, learning rate 0.003, betas 0.9 and 0.999 and epsilon 1e-8. Each matrix used a uniform initial distribution with limits ±1/sqrt(fan-in), zero biases and NumPy default_rng seeds 2026121610 through 2026121617. The tensor implementation used double precision. This is a higher-capacity comparison. It does not match parameter or optimisation budgets.

development.json stores inputs and branch outcomes from the 144 development layouts. development_checks.json supplies archived grouped out-of-fold predictions. objective.py checks the final training objectives and first-order residuals from frozen coefficients. The verification script recounts held-out scores without re-estimating the folds. The joint coefficients in joint.json map the quadratic expansion to four clearances. Each row uses its two ground-truth limiting roles only in the training loss. The measured contrast is the smaller-drive minimum clearance minus the larger-drive minimum clearance. A positive clearance difference favors smaller drive, so its orientation is opposite to that of the risk difference. The added terms are the squared residual of this clearance contrast at the training roles and, for measured absolute risk differences of at least 0.01, a squared hinge with a 0.001 m margin. All residuals have unit weight. The ridge term is 0.001 times the number of training starts times the sum of squared non-intercept coefficients. At inference each branch uses its own predicted minimum. Testing used no true roles. The post hoc diagnostic in role_check holds predicted clearances fixed while reading out the two measured limiting roles. It uses future information only for error attribution.

For Study D, draw 48 layouts with replacement 2,000 times using NumPy default_rng seed 2026121615. Keep all four starts together. Intervals use the 2.5 and 97.5 percentiles of mean paired absolute error differences. The archived original-only criteria also appear under original_legacy with the earlier Study C resampling seed 2026121612. The D seed is used throughout the paper tables. No adjustment for multiple comparisons is applied. Layout resampling conditions on one controller, one development set and the frozen predictors.

These data support numerical checks on the recorded local interventions. They exclude raw physics states and training replay. The predictors never controlled the vehicle. No improvement in closed-loop safety, tracking after occlusion or real-world navigation follows from these comparisons. Preparation of these materials used OpenAI Codex. Release requires author approval.
"""


