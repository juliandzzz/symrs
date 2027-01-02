from symrs import E, Expr, func, sde


def partial(field, *coordinates):
    return func("symrs::systems::sde::partial", field, *coordinates)


def test_ito_conversion_observables_and_black_scholes_pde():
    x = E("x")
    system = sde.SdeSystem.scalar(x, "t", "x", "2*x")
    assert system.in_convention("stratonovich").drift == [E("-x")]
    assert system.in_convention("stratonovich").in_convention("ito").drift == [x]
    drift, brownian = system.ito_lemma("x**2")
    assert drift == E("6*x**2") and brownian == [E("4*x**2")]
    assert system.infinitesimal_generator(x**2) == drift
    forward_lhs, forward_rhs = system.fokker_planck().symbolic_equation("density")
    t = E("t")
    density = func("density", x, t)
    assert forward_lhs == partial(density, t)
    assert forward_rhs == partial(2 * x**2 * density, x, x) - partial(x * density, x)
    lhs, rhs = system.feynman_kac(1).symbolic_equation("option_value")
    value = func("option_value", x, t)
    assert (
        lhs == partial(value, t) + x * partial(value, x) + 2 * x**2 * partial(value, x, x) - value
    )
    assert rhs == 0
    equation = system.moment_ode_system(2).equation([2])
    assert equation is not None and all(isinstance(part, Expr) for part in equation)


def test_backward_equation_is_undiscounted_feynman_kac():
    system = sde.SdeSystem.scalar("x", "t", 0, 1)
    backward = system.backward_equation().symbolic_equation("u")
    assert backward == system.feynman_kac(0).symbolic_equation("u")
    assert backward[1] == E(0)
    x, t = E("x"), E("t")
    field = func("u", x, t)
    assert backward[0] == partial(field, t) + partial(field, x, x) / 2
