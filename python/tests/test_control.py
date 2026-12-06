import pytest
from symrs import E
from symrs import control as ctrl


def test_state_space_routh_lyapunov_and_lqr():
    system = ctrl.StateSpace([[0, 1], [0, 0]], [[0], [1]], [[1, 0]], [[0]])
    assert system.charpoly("s") == E("s**2")
    assert system.transfer_matrix("s")[0][0].eval_f64({E("s"): 2}) == pytest.approx(0.25)
    assert system.controllability_rank() == system.observability_rank() == 2
    assert system.ackermann_gain([1, 3, 2]) == [[E(2), E(3)]]

    routh = ctrl.RouthTable([1, 3, "k", 2])
    margins = routh.stability_inequalities()
    assert any(value.eval_f64({E("k"): 0}) < 0 for value in margins)
    assert all(value.eval_f64({E("k"): 2}) > 0 for value in margins)
    assert ctrl.solve_lyapunov([[-2]], [[8]]) == [[E(2)]]
    assert ctrl.solve_lqr([[0]], [[1]], [[4]], [[1]]) == ([[E(2)]], [[E(2)]])


def test_state_space_object_methods_for_stability_and_exact_regulators():
    system = ctrl.StateSpace([[-2]], [[2]], [[1]], [[0]])

    routh = system.routh()
    assert isinstance(routh, ctrl.RouthTable)
    assert routh.is_hurwitz()
    assert routh.rhp_root_count() == 0
    assert system.solve_lyapunov(q=[[8]]) == [[E(2)]]
    assert system.solve_lqr(q=[[8]], r=[[1]]) == ([[E(1)]], [[E(2)]])
    with pytest.raises(ValueError, match="Q matrix dimensions"):
        system.solve_lyapunov([[1, 0]])


def test_routh_distinguishes_unstable_and_marginal_roots():
    unstable = ctrl.RouthTable([1, -1, -2])
    marginal = ctrl.RouthTable([1, 0, 2, 0, 1])

    assert not unstable.is_hurwitz()
    assert unstable.rhp_root_count() == 1
    assert not marginal.is_hurwitz()
    assert marginal.rhp_root_count() == 0
    with pytest.raises(ValueError, match="specialized coefficients"):
        ctrl.RouthTable([1, "k"]).rhp_root_count()
