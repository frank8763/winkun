"""Assemble a self-contained, derived-data Study E. No controller, scene origins or personal paths."""
import io,json,os,subprocess,zipfile,hashlib,tempfile,sys
from pathlib import Path
import numpy as np
from t1018_trial import R,E,D,OUT,AUTH,REPORT,read,feat,mlp,fixed,guard,frozen,response
W=E/'paper_20261216/supplement'
def encode(x):return json.dumps(x,separators=(',',':'),allow_nan=False).encode()
def make(check):
    guard()
    trial=read(OUT/'estimate/RESULT.json')
    data=trial['summary']
    physical=read(feat.RAW/'score/RESULT.json')
    auth=read(D/'T1017_TIMING_AUTHORIZATION.json')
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
    audit=read(R/'t1016_response/AUDIT.json')
    development={k:audit[k] for k in ('dev','truth','split','response','gaps','oof_response')}
    backup={}
    if any(q['x'] is None for q in starts):
        for mode in trial['raw']:
            backup[mode]=trial['raw'][mode][next(q['index'] for q in starts if q['x'] is None)]
    supplied=dict(responses=data['responses'],starts=starts,summary=data['start']['all'],sides=data['sides'],fallback=backup,
            patterns=check['patterns'],role_check=check['role_check'],eligibility=data['gate'],original=check['baseline'],original_contrasts=check['base_ci'],bounds=check['bounds'],direction_errors=check['errors'],comparisons=check['comparisons'])
    return {'study_E.json':encode(supplied),'development_checks.json':encode(development),
        'ridge.json':(W/'frozen.json').read_bytes(),'direct.json':mlp.WEIGHTS.read_bytes(),
        'scan_features.py':(W/'scan_features.py').read_bytes(),'verify.py':(E/'t1018_verify.py').read_bytes(),
        'development.json':(W/'development.json').read_bytes(),'response.json':response.WEIGHTS.read_bytes(),
        'README.md':README.encode()}
README="""# Study E. Within-layout speed responses

Execute python -B verify.py with NumPy and assertions enabled in the extracted folder. Expected output is in expected.txt. The script checks the file list, recomputes features from observations, checks predictions for the seven compared models, and reports endpoints, grouped intervals and support. The historical recurrent model in some summary fields is outside this derived-data check. No simulator, controller, training or network connection is required. Very small numerical variation is possible.

## Design

Study E has 48 independent starting layouts drawn within the same local simulation family. The changing pedestrian is in front in even-numbered layouts and behind in odd-numbered layouts, using zero-based indices. The other pedestrian stays on an identical trajectory. Each layout consists of far/slow, far/fast, near/slow and near/fast in that order. Far minus near is 0.05 m in front and 0.07 m behind at 1 s. Fast minus slow is 0.040 and 0.046 m/s, respectively. Initial lateral distances include a 0.219 m offset. Speed towards the axis is 0.438 minus the stated speed for the first 0.5 s and the stated speed through 12 s. Initial and decision-time positions therefore coincide across the speed factor. A geometric crossing time does not specify the time of contact.

Use within-layout indices (0,1) and (2,3) for speed at fixed distance, (0,2) and (1,3) for distance at fixed speed, and (1,2) for the separate conflict comparison. The farther pedestrian in the last comparison crosses the initial axis earlier. Count this diagonal separately. Layouts, starts and pairs have different denominators. Only the four primary edges per layout enter pooled reversal and retention metrics.

The vehicle at each start is identical across its three branches through 1 s. The intervention subtracts or adds 0.4 to the pre-tanh drive for 0.2 s at unchanged steering. The frozen recurrent controller then resumes. With g the minimum pedestrian clearance from the intervention onward in metres, cost is clip(1 - g/0.1, 0, 1). Contact sets the contacted person's gap to zero. Delta is smaller cost minus larger cost. Negative favors smaller drive. Safe arrival requires arrival and at least 0.05 m clearance throughout. A direction is eligible when the prefix minimum reaches 0.05 m and the absolute measured delta reaches 0.01. Predictions within ±1e-12 of zero are ties and receive no credit. Regression keeps all starts. An eligible pair requires both endpoints to be eligible. The signs of measured deltas distinguish reversals from same-direction pairs.

## Files

study_E.json contains starts, summaries, pair descriptors and prespecified checks. A start records scan (six observations), actions (smaller and larger drive, each paired with steering), x (the 21 reconstructed inputs), gaps (action by person), safe (smaller, larger), center (nominal safe), speed_windows (nominal, smaller, larger path speeds before and after the pulse), arms (same order, whole-trajectory minima for all three cylinders), and conditions (front then rear, each with distance in metres and speed in m/s). hit contains simulated beam IDs for diagnostics. Neither conditions nor IDs enter prediction. A change in that person's beam membership at any interior observation from 0.2 through 0.8 s counts as a switch. The first 48 channels of scan store one minus range divided by 6 m across a 270-degree aperture. The sensor sits 0.48 m forward of the vehicle reference. See scan_features.py for all coordinates. Circle fitting assumes rigid cylinders and lateral crossings.

ridge.json stores the five original quadratic estimators. direct.json stores the frozen piecewise-linear ensemble. Both use the same 21 inputs with training-only location and scale statistics and clipping at ±4. The ensemble maps these to a single standardised contrast using two 64-unit ReLU layers with biases and a linear output. The six parameter arrays alternate matrices and bias rows with an outer index for the eight members. Predictions are averaged, unstandardised and clipped to ±1. All eight initialisations were retained. Six grouped folds and one final full-data fit used only the three earlier development batches. Within each batch, fold equals layout index modulo six. The objective per member is mean squared error on the standardised target plus 0.0001 times the sum of squared weights excluding biases. Adam used 600 full-batch steps, learning rate 0.003, betas 0.9 and 0.999 and epsilon 1e-8. Each matrix used a uniform initial distribution with limits ±1/sqrt(fan-in), zero biases and NumPy default_rng seeds 2026121610 through 2026121617. The tensor implementation used double precision. This is a higher-capacity comparison. It does not match parameter or optimisation budgets.

development.json contains derived inputs and minimum clearances from three development batches. Within each four-start block the slow/fast order for front and rear is SS, SF, FS, FF. development_checks.json holds recorded out-of-fold predictions. The response penalty sums squared differences of the four clearance residuals across the four one-person speed edges per layout. It has unit weight. response.json holds the resulting coefficients. The original ridge penalty is 0.001 times the training count, with an unpenalised intercept. The verification script checks first-order conditions on the full training data and recounts stored out-of-fold predictions. It does not train any model. At inference, no paired input is required.

Use NumPy default_rng with seed 2026121618 and 2,000 draws of 48 intact layouts, or 24 for each side’s response errors. For the response error, take the absolute residual of the measured fast-minus-slow change in the varied pedestrian’s clearance, average over both actions and distances within a layout and compare models using the same resampled layouts. Intervals use the 2.5 and 97.5 percentiles without multiplicity adjustment. These checks are local and conditional on the fixed controller and fitted readouts. No simulator assets or policy weights are supplied.
"""
