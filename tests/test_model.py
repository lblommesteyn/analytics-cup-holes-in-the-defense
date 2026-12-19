"""Unit tests for the model (no data download needed): python -m pytest tests"""

import numpy as np

from spaceholes.config import GRID_Q, RIM
from spaceholes.control import control_probabilistic, control_voronoi
from spaceholes.value import value_geometric


def _team(xy):
    xy = np.asarray(xy, dtype=np.float32)[None]  # (1, 5, 2)
    zeros = np.zeros_like(xy)
    pe = np.full(xy.shape[:2], 1.0, dtype=np.float32)
    det = np.ones(xy.shape[:2], dtype=np.int8)
    return xy, zeros, pe, det


def _control(off, de, method="clark"):
    o, ov, ope, odet = _team(off)
    d, dv, dpe, ddet = _team(de)
    return control_probabilistic(o, ov, ope, odet, d, dv, dpe, ddet, method=method)[0]


OFF = [(-30, -15), (-25, 10), (-15, 0), (-35, 18), (-20, -5)]
DEF = [(-33, -13), (-28, 8), (-18, 2), (-37, 15), (-24, -3)]


def test_control_is_a_probability():
    c = _control(OFF, DEF)
    assert c.shape == (len(GRID_Q),)
    assert np.all((c >= 0) & (c <= 1))


def test_identical_teams_split_the_court():
    c = _control(OFF, OFF)
    assert np.allclose(c, 0.5, atol=1e-3)


def test_space_at_an_attacker_belongs_to_the_offense():
    c = _control(OFF, DEF)
    for x, y in OFF:
        j = np.linalg.norm(GRID_Q - (x, y), axis=1).argmin()
        assert c[j] > 0.8


def test_clark_matches_numerical_integration():
    clark = _control(OFF, DEF, "clark")
    exact = _control(OFF, DEF, "integral")
    assert np.mean(np.abs(clark - exact)) < 0.03


def test_probabilistic_hardens_to_voronoi_when_static():
    o, _, _, _ = _team(OFF)
    d, _, _, _ = _team(DEF)
    vor = control_voronoi(o, d)[0]
    c = _control(OFF, DEF)
    assert np.mean((c > 0.5) == (vor > 0.5)) > 0.9


def test_value_map_prefers_the_rim():
    v = value_geometric()
    rim = np.linalg.norm(GRID_Q - RIM, axis=1).argmin()
    midrange = np.linalg.norm(GRID_Q - (RIM[0] + 15, 0), axis=1).argmin()
    assert v[rim] > v[midrange] > 0
