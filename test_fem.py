"""Checks of the four models against exact solutions and equilibrium."""
import numpy as np
import pytest

import beam
import quadratic_bar
import tapered_bar
import truss


def order(coarse, fine):
    """Convergence order from the errors before and after doubling the elements."""
    return np.log2(abs(coarse) / abs(fine))


def test_tapered_bar_converges_to_exact_solution():
    t = tapered_bar
    exact = t.exact_displacement(t.L, t.L, t.F, t.E)
    errors = [t.calc_disp(t.L, n, t.F, t.E, t.BC)[0][-1] - exact for n in (32, 64)]
    assert abs(errors[1]) < 1e-4 * exact
    assert order(*errors) == pytest.approx(2, abs=0.05)


def test_tapered_bar_carries_the_load_in_every_element():
    t = tapered_bar
    _, _, stress = t.calc_disp(t.L, 4, t.F, t.E, t.BC)
    areas = t.Shape(t.L, 4, t.W_START, t.W_END, t.T).sections
    assert stress * areas == pytest.approx(t.F)


def test_tapered_bar_prescribed_displacements_in_any_order():
    t = tapered_bar
    u, _, _ = t.calc_disp(t.L, 4, t.F, t.E, np.array([[5, 1], [0.1, 0.02]]))
    assert u[[0, 4]] == pytest.approx([0.02, 0.1])


def test_truss_matches_equilibrium_by_hand():
    _, _, stress, reactions = truss.calc_ussr(truss.E, truss.BC, truss.F, truss.CON, truss.NODE_POS, truss.AREA)
    # Node 2: the inclined bar takes the vertical load, the horizontal bar balances it
    inclined = -1000 * np.hypot(125, 100) / 100
    assert stress * truss.AREA == pytest.approx([inclined, 1250])
    assert reactions == pytest.approx([1250, 1000, 0, 0, -1250, 0], abs=1e-9)


def test_truss_support_displacement_leaves_free_nodes_in_equilibrium():
    bc = np.array([[1, 2, 5, 6], [0.5, 0, 0, 0]])
    _, _, _, reactions = truss.calc_ussr(truss.E, bc, truss.F, truss.CON, truss.NODE_POS, truss.AREA)
    # The truss is statically determinate, so moving a support does not change the forces
    assert reactions == pytest.approx([1250, 1000, 0, 0, -1250, 0], abs=1e-9)


def test_quadratic_bar_is_third_order():
    errors = [quadratic_bar.solve_and_compare(n)[3] for n in (8, 16)]
    assert order(*errors) == pytest.approx(3, abs=0.05)


@pytest.mark.parametrize("n", [1, 5])
def test_constant_beam_is_exact_at_the_nodes(n):
    v, _, moment = beam.compute_beam(n)
    assert v[-1] == pytest.approx(beam.exact_tip_deflection(), rel=1e-9)
    assert moment == pytest.approx(beam.exact_moment(np.linspace(0, beam.L, n + 1)), abs=1e-6)


def test_constant_beam_under_point_load(monkeypatch):
    monkeypatch.setattr(beam, "A_LOAD", 0)
    monkeypatch.setattr(beam, "B_LOAD", 0)
    v, rotation, _ = beam.compute_beam(4)
    EI = beam.E * beam.second_moment(0, beam.H0)
    assert v[-1] == pytest.approx(-beam.P * beam.L ** 3 / (3 * EI))
    assert rotation[-1] == pytest.approx(-beam.P * beam.L ** 2 / (2 * EI))


@pytest.mark.parametrize("section, expected", [("start", 1), ("midpoint", 2), ("integrated", 4)])
def test_tapered_beam_convergence_order(section, expected):
    exact = beam.exact_tip_deflection(beam.H1)
    errors = [beam.compute_beam(n, beam.H1, section)[0][-1] - exact for n in (16, 32)]
    assert order(*errors) == pytest.approx(expected, abs=0.1)
