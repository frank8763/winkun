"""Separate action saturation from the approach-time differences in archived runs."""

import argparse
import math
from pathlib import Path
import time

import numpy as np

import memory_weighted_approach_alignment as alignment


core = alignment.core
DOC = core.DOC / "approach_clipping"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor
SQRT2 = math.sqrt(2.)
SQRT2PI = math.sqrt(2. * math.pi)


def clipped_expectation(mean, sigma):
    lower, upper = (-1.-mean) / sigma, (1.-mean) / sigma
    low_mass = .5 * math.erfc(-lower / SQRT2)
    high_mass = .5 * math.erfc(upper / SQRT2)
    pdf_gap = (math.exp(-.5 * lower**2) - math.exp(-.5 * upper**2)) / SQRT2PI
    return high_mass-low_mass + mean*(1.-low_mass-high_mass) + sigma*pdf_gap


def quadrature_expectations(means, sigma):
    points, weights = np.polynomial.legendre.leggauss(48)
    cuts = np.stack([np.full_like(means, -10.),
                     ((-1.-means) / sigma).clip(-10., 10.),
                     ((1.-means) / sigma).clip(-10., 10.),
                     np.full_like(means, 10.)], axis=0)
    result = np.zeros_like(means)
    for low, high in zip(cuts[:-1],cuts[1:],strict=True):
        half = .5 * (high - low)
        standard = .5*(low+high)[...,None] + half[...,None]*points
        commands = (means[...,None] + sigma[...,None]*standard).clip(-1.,1.)
        density = np.exp(-.5*standard**2) / SQRT2PI
        result += half * ((commands*density) @ weights)
    return result


def expectation(means, sigma, audit):
    if audit:
        return quadrature_expectations(means, sigma)
    return np.asarray([[clipped_expectation(mu, scale) for mu,scale in zip(row,sigma,strict=True)]
                       for row in means])


def study(aligned, source, audit):
    actions, deterministic = alignment.controls(source, audit)
    mu, sigma = source["locations"], source["sigma"]
    assert sigma.tolist() == [.05,.05] and np.isfinite(mu).all()
    expected = expectation(mu, sigma, audit)
    probe = expectation(np.asarray([[-1.,-1.],[0.,0.],[1.,1.]]), sigma, audit)
    assert abs(probe[1,0]) < 1e-14 and abs(probe[0,0]+probe[2,0]) < 1e-14
    assert 0.97 < probe[2,0] < 1.
    windows = {}
    for label, window in aligned["windows"].items():
        rows = slice(window["start"],window["stop_exclusive"])
        actual = actions[rows]
        base = deterministic[rows]
        stochastic_mean = expected[rows]
        windows[label] = dict(
            rows=len(base),
            nominal_upper_saturation=int((base[:,0] == 1.).sum()),
            actual_minus_deterministic=alignment.numeric((actual-base).mean(axis=0)),
            expectation_minus_deterministic=alignment.numeric((stochastic_mean-base).mean(axis=0)),
            actual_minus_expectation=alignment.numeric((actual-stochastic_mean).mean(axis=0)))
        assert windows[label]["actual_minus_deterministic"] == window["mean_difference_from_clipped_mean"]
    return dict(role=aligned["role"], windows=windows, upper_limit_probe=round(float(probe[2,0]),8))


def solve(auth, audit):
    isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    deadline = min(auth["stop_epoch"],time.time()+auth["audit_limit_s" if audit else "main_limit_s"])
    assert core.read(alignment.DOC/"EXECUTION.json")["state"] == "INDEPENDENT_AUDIT_PASS"
    assert core.read(alignment.DOC/"BACKUP_READBACK_RECEIPT.json")["state"] == "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"
    previous = core.read(alignment.RUN/"main_result.json")
    results = []
    for (item,source,_), aligned in zip(alignment.sources(auth),previous["summaries"],strict=True):
        if time.time() >= deadline-5:
            raise TimeoutError("Fixed clipping readout cutoff")
        SUPERVISOR.check_resources()
        assert item["role"] == aligned["role"] and item["sha256"] == aligned["sha256"]
        if item["arrived"]:
            results.append(study(aligned,source,audit))
    first, second = results
    concordance = {}
    for phase in first["windows"]:
        left = first["windows"][phase]["actual_minus_expectation"]
        right = second["windows"][phase]["actual_minus_expectation"]
        concordance[phase] = ["positive" if min(x,y) > alignment.SIGN_EPS else
                              "negative" if max(x,y) < -alignment.SIGN_EPS else "none"
                              for x,y in zip(left,right,strict=True)]
    return dict(state="CLIPPED_POLICY_EXPECTATION_RECONSTRUCTED", results=results,
                centered_direction=concordance, family_count=1, native=0, native_physics_steps=0,
                optimizer_steps=0, model_calls=0, elapsed_seconds=time.monotonic()-started,
                isolation_sampled_seconds=isolated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise", action="store_true")
    mode.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = core.read(DOC/"AUTHORIZATION.json")
    if args.supervise:
        SUPERVISOR.DOC, SUPERVISOR.RUN, SUPERVISOR.ENTRY = DOC,RUN,Path(__file__).resolve()
        SUPERVISOR.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP = True
        SUPERVISOR.main()
    else:
        role = "audit" if args.audit else "main"
        core.write(RUN/f"{role}_result.json",solve(auth,args.audit))
