"""Independently check live gradients before replaying the exact stored Adam inputs."""

import json
import math

import numpy as np

from new_skill_update_preflight import primitive


ROUNDING = 1e-12


class Journal:
    def __init__(self, run, arm, audit, torch):
        self.run = run
        self.arm = arm
        self.audit = audit
        self.torch = torch
        self.max_error = {}

    def tensor(self, label, index, actual, *, exact=False):
        path = self.run / f"{self.arm}_{label}_{index+1:02d}.npy"
        observed = actual.detach().numpy()
        assert np.isfinite(observed).all()
        if not self.audit:
            with path.open("xb") as f:
                np.save(f, observed, allow_pickle=False)
            return actual
        reference = np.load(path, allow_pickle=False)
        assert observed.shape == reference.shape and observed.dtype == reference.dtype
        error = float(np.abs(observed-reference).max())
        limit = 0.0 if exact else ROUNDING*max(1.0, float(np.abs(reference).max()))
        assert error <= limit, (label, index, error, limit)
        self.max_error[label] = max(self.max_error.get(label, 0.), error)
        return self.torch.from_numpy(reference.copy())

    def gradients(self, label, index, params):
        sizes = [p.numel() for p in params]
        flat = self.torch.cat([p.grad.detach().flatten() for p in params])
        expected = self.tensor(label, index, flat)
        if self.audit:
            for parameter, chunk in zip(params, expected.split(sizes), strict=True):
                parameter.grad.copy_(chunk.reshape(parameter.shape))

    def finish(self, trace):
        path = self.run / f"{self.arm}_LEARNING_TRACE.json"
        if not self.audit:
            with path.open("x") as f:
                json.dump(trace, f, indent=2, allow_nan=False, default=primitive)
                f.write("\n")
            return trace
        reference = json.loads(path.read_text())
        assert trace["advantages_sha256"] == reference["advantages_sha256"]
        assert trace["accepted"] == reference["accepted"]
        for item, saved in zip(trace["actor"], reference["actor"], strict=True):
            for key in ("accepted", "clipped_grad_sha256", "policy_sha256", "adam_sha256"):
                assert item[key] == saved[key], key
            for key in ("loss", "pre_clip_gradient_norm", "step_norm"):
                assert math.isclose(item[key], saved[key], abs_tol=ROUNDING, rel_tol=ROUNDING), key
            for key in ("ppo", "hold_max"):
                assert math.isclose(item["proposal"][key], saved["proposal"][key],
                                    abs_tol=ROUNDING, rel_tol=ROUNDING), key
        for item, saved in zip(trace["value"], reference["value"], strict=True):
            for key in ("value_sha256", "adam_sha256"):
                assert item[key] == saved[key], key
            for key in ("loss", "pre_clip_gradient_norm"):
                assert math.isclose(item[key], saved[key], abs_tol=ROUNDING, rel_tol=ROUNDING), key
        with (self.run/f"{self.arm}_COLD_GRADIENT_COMPARISON.json").open("x") as f:
            json.dump(dict(max_absolute_error=self.max_error, state="ACTUAL_GRADIENTS_VERIFIED_AND_REPLAYED"), f,
                      indent=2, allow_nan=False)
            f.write("\n")
        return reference
