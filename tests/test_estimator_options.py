"""Tests for the opt-in estimator ("mean") and the kinematic limit with the mass window.

Run with:  python -m pytest tests
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "source")))

import FastMTT  # noqa: E402

RNG = np.random.default_rng(7)


def _toy_inputs(n=60):
    leptons = np.zeros((n, 2, 6))
    leptons[:, :, 0] = 1                       # hadronic
    leptons[:, :, 1] = RNG.uniform(25, 80, (n, 2))
    leptons[:, :, 2] = RNG.uniform(-2, 2, (n, 2))
    leptons[:, 0, 3] = RNG.uniform(-np.pi, np.pi, n)
    leptons[:, 1, 3] = leptons[:, 0, 3] + np.pi + RNG.normal(0, 0.3, n)
    leptons[:, :, 4] = RNG.uniform(1.0, 1.4, (n, 2))   # heavy visible mass: large kinematic limit
    leptons[:, :, 5] = 10
    metx, mety = RNG.normal(0, 20, n), RNG.normal(0, 20, n)
    covMET = np.broadcast_to(np.diag([300.0, 300.0]), (n, 2, 2)).copy()
    return leptons, metx, mety, covMET


def test_mean_estimator_is_weighted_mean_of_log_x():
    f = FastMTT.FastMTT()
    f.estimator = "mean"
    pairs = np.column_stack((np.repeat(np.arange(1, 101)/100, 100), np.tile(np.arange(1, 101)/100, 100)))
    like = np.exp(-0.5*(((pairs[:, 0] - 0.4)/0.05)**2 + ((pairs[:, 1] - 0.7)/0.1)**2))
    like[pairs[:, 0] > 0.45] = 0.0
    f.myLikelihood.value = lambda x: np.stack([-like, np.ones(len(x))])   # 2nd event: everything excluded
    f.scan()
    w = like/like.sum()
    np.testing.assert_allclose(f.BestX[0], np.exp(w @ np.log(pairs)))
    np.testing.assert_allclose(f.BestX[1], pairs[0])          # no weight at all: falls back to argmax

    f.estimator = "max"
    f.scan()
    np.testing.assert_allclose(f.BestX[0], pairs[np.argmax(like)])


def test_kinematic_limit_with_window():
    leptons, metx, mety, covMET = _toy_inputs()
    f = FastMTT.FastMTT()
    f.myLikelihood.enableLikelihoodComponents(window=True, mass=False)
    f.run(leptons.copy(), metx, mety, covMET)
    lik = f.myLikelihood
    below = ((f.pairs[:, 0] < np.minimum(1, lik.mVisOverTauSquare1)[:, None])
             | (f.pairs[:, 1] < np.minimum(1, lik.mVisOverTauSquare2)[:, None]))
    assert below.any()
    upstream = lik.value(f.pairs)
    assert (upstream[below] < 0).any()               # upstream window mode allows some unphysical x
    lik.enforce_kinematic_limit = True
    limited = lik.value(f.pairs)
    assert (limited[below] == 1.0).all()
    np.testing.assert_array_equal(limited[~below], upstream[~below])
