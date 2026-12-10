"""Tests for reading per-event SV covariances and for the mass-likelihood switch.

Run with:  python -m pytest tests
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "source")))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "examples")))

import FastMTT_IO  # noqa: E402
from FastMTT_IO import (COV_EIGEN_FLOOR, PV_SIGMA_WITH_SV_COV, rounding_variance,  # noqa: E402
                        stored_vertex_covariances)
from batch_processing import _vertex_inputs, vertex_covariance_source  # noqa: E402


def _frame(cov_leg1, sv_leg1, has1=True):
    """Two events; leg 1 carries the given covariance and SV position, leg 2 has no SV."""
    d = {"PVBS_x": [0.0, 0.0], "PVBS_y": [0.0, 0.0], "PVBS_z": [0.0, 0.0],
         "hasRefitSV_1": [has1, has1], "hasRefitSV_2": [False, False]}
    for c, v in zip("xyz", sv_leg1):
        d[f"sv_{c}_1"] = [v, v]
        d[f"sv_{c}_2"] = [0.0, 0.0]
    for i in range(3):
        for j in range(i + 1):
            d[f"sv_cov{i}{j}_1"] = [cov_leg1[i, j]]*2
            d[f"sv_cov{i}{j}_2"] = [-9999.0]*2
    return pd.DataFrame(d)


def test_rounding_variance_matches_10_bit_step():
    # |z| in [2, 4) cm: step 2^(1-10) cm = 19.53 um
    assert np.isclose(np.sqrt(12*rounding_variance(3.0)), 2.0**-9)
    assert rounding_variance(0.0) == 0.0


def test_stored_covariance_is_read_rounded_and_regularised():
    cov = np.diag([4e-6, 1e-8, -1e-9])                  # last eigenvalue negative, as rounding can produce
    df = _frame(cov, (0.1, 0.0, 3.0))
    SV = np.array([[[0.1, 0.0, 3.0], [0.0, 0.0, 0.0]]]*2)
    covPV, covSV = stored_vertex_covariances(df, SV, np.array([[True, False]]*2))
    c = covSV[0, 0]
    assert np.allclose(c, c.T)
    assert np.isclose(c[0, 0], 4e-6 + rounding_variance(0.1))
    assert np.isclose(c[2, 2], max(-1e-9 + rounding_variance(3.0), COV_EIGEN_FLOOR))
    assert np.all(np.linalg.eigvalsh(covSV[:, 0]) >= COV_EIGEN_FLOOR*(1 - 1e-9))
    # leg without SV: sentinel values are not used
    _, placeholder = FastMTT_IO.placeholder_vertex_covariances(2)
    assert np.allclose(covSV[:, 1], placeholder[:, 1])
    assert np.allclose(np.sqrt(np.diag(covPV[0])), PV_SIGMA_WITH_SV_COV)


def test_covariance_source_selection():
    df = _frame(np.eye(3)*1e-8, (0.1, 0.0, 1.0))
    assert vertex_covariance_source(df.columns) == "file"
    assert vertex_covariance_source(df.columns, "placeholder") == "placeholder"
    plain = df.drop(columns=[c for c in df.columns if c.startswith("sv_cov")])
    assert vertex_covariance_source(plain.columns) == "placeholder"
    with pytest.raises(ValueError):
        vertex_covariance_source(plain.columns, "file")
    v_file = _vertex_inputs(df)
    v_const = _vertex_inputs(df, sv_cov="placeholder")
    assert not np.allclose(v_file["covSV"][:, 0], v_const["covSV"][:, 0])


def test_mass_switch_reaches_the_likelihood():
    FastMTT_IO.init_worker(window=True, gj=False, mass=False)
    assert FastMTT_IO.global_fMTT.myLikelihood.enable_mass is False
    FastMTT_IO.init_worker(window=True, gj=False)
    assert FastMTT_IO.global_fMTT.myLikelihood.enable_mass is True
