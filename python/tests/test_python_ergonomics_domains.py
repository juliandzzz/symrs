"""Domain APIs compose without re-parsing expressions or rebuilding formulas."""

from fractions import Fraction

from symrs import Symbol
from symrs.commutative import PolynomialIdeal
from symrs.crnt import ReactionNetwork
from symrs.real_geometry import Eq, Ge, exists
from symrs.verify import Gt, SmtFormula, smt_solve_all


def test_mass_action_residuals_compose_with_ideals_and_decisions() -> None:
    a = Symbol("A")
    b = Symbol("B")
    network = ReactionNetwork([("A -> B", 2), ("B -> A", 1)])

    residuals = network.steady_state_equations()
    ideal = PolynomialIdeal(residuals, [a, b])
    steady_state = Eq(ideal.groebner_basis()[0])
    positive_class = steady_state & Ge(a, Fraction(1, 2)) & Eq(a + b, 3)

    assert exists(a, exists(b, positive_class)).decide().is_true
    assert SmtFormula.from_real_formula(positive_class).solve().is_sat
    assert smt_solve_all([positive_class, Gt(a, 1)]).is_unsat