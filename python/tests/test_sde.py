from symrs import E, Expr, sde


def test_ito_conversion_observables_and_black_scholes_pde():
    x = E("x")
    system = sde.SdeSystem.scalar(x, "t", "x", "2*x")
    assert system.in_convention("stratonovich").drift == [E("-x")]
    assert system.in_convention("stratonovich").in_convention("ito").drift == [x]
    drift, brownian = system.ito_lemma("x**2")
    assert drift == E("6*x**2") and brownian == [E("4*x**2")]
    assert system.infinitesimal_generator(x**2) == drift
    forward_lhs, forward_rhs = system.fokker_planck().symbolic_equation("density")
    assert "partial" in str(forward_lhs) and "density" in str(forward_rhs)
    lhs, rhs = system.feynman_kac(1).symbolic_equation("option_value")
    assert "partial" in str(lhs) and "option_value" in str(lhs) and rhs == E(0)
    equation = system.moment_ode_system(2).equation([2])
    assert equation is not None and all(isinstance(part, Expr) for part in equation)


def test_backward_equation_is_undiscounted_feynman_kac():
    system = sde.SdeSystem.scalar("x", "t", 0, 1)
    backward = system.backward_equation().symbolic_equation("u")
    assert backward == system.feynman_kac(0).symbolic_equation("u")
    assert backward[1] == E(0)
    assert "u" in str(backward[0])
