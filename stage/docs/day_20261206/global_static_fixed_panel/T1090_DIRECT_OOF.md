# The direct neural baseline in Section 6.5

The neural ensemble reduced the pooled out-of-fold RMSE by 32.5% and MAE by 36.1% relative to direct quadratic ridge regression. Both errors decreased in all six folds. This comparison establishes the strength of the direct baseline on development data. Table 4 asks a separate question on four later panels, comparing the fixed-role model with the final ensemble.

## Recount the development errors

Use Python 3.9 or later with its standard library. Download the [observed contrasts and stored predictions](T1090_DIRECT_OOF.json) and [checking script](../../../experiments/t817_direction_control/t1090_check_direct_oof.py) alongside the [anonymous review archive](Stage_RAS_Review_T1090_v4.zip). The two companion files are separate from the archive. From the directory containing all three files, run

    python3 -I -B t1090_check_direct_oof.py Stage_RAS_Review_T1090_v4.zip T1090_DIRECT_OOF.json

The checker reads the archived development rows in S1 without executing any archived code. It checks the two input digests, row order, measured costs, contrast signs and the two published RMSE values. It prints the counts and errors below at higher precision. It requires no model weights, simulator, network or GPU.

| Held-out fold | Layouts | Starts | Ridge RMSE | Ensemble RMSE | Ridge MAE | Ensemble MAE |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 24 | 96 | 0.04955 | 0.03522 | 0.04019 | 0.02609 |
| 1 | 24 | 96 | 0.05327 | 0.03722 | 0.04180 | 0.02730 |
| 2 | 24 | 96 | 0.05804 | 0.03742 | 0.04788 | 0.02886 |
| 3 | 24 | 96 | 0.05004 | 0.03486 | 0.04029 | 0.02709 |
| 4 | 24 | 96 | 0.05773 | 0.03660 | 0.04521 | 0.02796 |
| 5 | 24 | 96 | 0.04943 | 0.03362 | 0.03987 | 0.02585 |
| Pooled | 144 | 576 | 0.05314 | 0.03585 | 0.04254 | 0.02719 |

Errors are dimensionless. The target is the risk of the smaller command minus that of the larger command. For each action, the risk is one minus the minimum of the two future person-specific gaps in metres divided by 0.1 m, clipped to [0, 1]. Include weak contrasts in both errors. Pool squared errors over all 576 starts before taking the square root. Averaging the six RMSE values gives a different number.

## How the archived predictions were obtained

Each of three development batches contains 48 layouts with four starts per layout. The zero-based fold is the within-batch layout index modulo six. Each fit uses 480 starts from 120 layouts. All four starts from each held-out layout stay together. Training sets overlap across folds, so the six rows are dependent. The fold breakdown is a descriptive check of the original pooled result.

Both direct methods used the same 21 inputs. Each fit used its own training means and population standard deviations, with an input scale floor of 10⁻⁶ and standardised inputs clipped to [−4, 4]. Ridge regression used an intercept, 21 linear terms and 231 products including squares. The diagonal penalty was 0.48 on all terms except the intercept. Its target was the unstandardised risk difference.

The ensemble used eight fully connected networks, each with 21 inputs, two 64-unit ReLU layers, and a scalar linear output. Each network had 5,633 parameters. NumPy default_rng seeds 2026121610 through 2026121617 initialised the members. Each layer drew its weights uniformly within ±1/√fan-in and used zero biases. The target used its training mean and population standard deviation. Each member minimised full-batch mean squared error plus 10⁻⁴ times the sum of squared weights, excluding biases. Training used double precision and 600 Adam steps with a learning rate of 0.003, β₁ = 0.9, β₂ = 0.999 and ε = 10⁻⁸. Average all eight outputs, restore the target scale and clip the result to [−1, 1]. The original implementation used NumPy 2.2.6 and PyTorch 2.11.0+cu128.

The six development fits and one final fit used 33,600 member updates across the eight networks. These were auxiliary regression updates. The vehicle controller remained frozen. The two direct methods had different capacities and optimisation budgets.

## What readers can verify

- The companion JSON contains three arrays of length 576. The two prediction columns are named `ridge` and `mlp`. The `target` column is checked against S1. The file preserves the original numerical values and byte order. The checker reconstructs fold membership from row order. These saved vectors alone cannot prove which rows were used during fitting.
- The final ensemble used all 576 development starts. S3 stores its predictions for C–F together with the fixed-role predictions in the order `[fixed roles, ensemble]`. Its own checker recomputes performance from those values. The six development fits do not generate the Table 4 predictions. The review archive omits the neural training code and network weights.
- The two scan encodings serve different studies. For a stored channel value x, S1 reconstructs range as 6(1 − x) metres. The sustained-intervention observations in S3 use 6x metres, so x = 1 represents maximum range in that replay. The C–F prediction records in S3 contain no scan vectors. Do not apply the sustained-intervention decoder to S1.
- No physical trajectories were regenerated. The archived outcomes support offline prediction comparisons only. The study does not estimate a closed-loop safety benefit.
