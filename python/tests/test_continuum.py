"""End-to-end tests for the four continuum mechanics namespaces."""

from __future__ import annotations

from collections.abc import Callable
from fractions import Fraction
from importlib import import_module
from typing import cast

import pytest
from symrs import Expr, I, erfc, exp, parse
from symrs.continuum import elasticity, fluids, integrable_pde, plasma


def test_continuum_namespaces_are_importable() -> None:
    assert import_module("symrs.continuum.elasticity") is elasticity
    assert import_module("symrs.continuum.fluids") is fluids
    assert import_module("symrs.continuum.integrable_pde") is integrable_pde
    assert import_module("symrs.continuum.plasma") is plasma


def test_pressure_closures_distinguish_euler_equations() -> None:
    chart = fluids.Geometry.cartesian_3d("t", "x", "y", "z")
    reciprocal = parse("(1 + t)^-1")
    velocity = [parse("x") * reciprocal, 0, 0]
    density = 2 * reciprocal
    pressure = Fraction(3, 4) * density * density
    barotropic = fluids.FluidState(velocity, density, fluids.PressureLaw.barotropic(pressure))
    gas = fluids.FluidState(velocity, density, fluids.PressureLaw.ideal_gas(pressure, 2))
    wrong = fluids.FluidState(velocity, density, fluids.PressureLaw.ideal_gas(pressure, 3))

    barotropic_residual = fluids.fluid_residuals(chart, barotropic)
    gas_residual = fluids.fluid_residuals(chart, gas, fluids.Stress.inviscid())
    wrong_residual = fluids.fluid_residuals(chart, wrong)

    assert barotropic_residual.is_zero() and barotropic_residual.pressure is None
    assert gas_residual.is_zero()
    assert gas_residual.pressure is not None and gas_residual.pressure.is_zero()
    assert wrong_residual.continuity.is_zero()
    assert all(component.is_zero() for component in wrong_residual.momentum)
    assert wrong_residual.pressure is not None and not wrong_residual.pressure.is_zero()
    assert gas.pressure_law.gamma == 2


def test_constant_density_navier_stokes_needs_viscosity_to_balance_pressure() -> None:
    chart = fluids.Geometry.cartesian_2d("t", "x", "y")
    flow = fluids.plane_poiseuille(chart, 2, 4, Fraction(1, 2))
    state = fluids.FluidState(flow.velocity, 3, fluids.PressureLaw.incompressible(flow.pressure))
    viscous = fluids.Stress.newtonian(Fraction(1, 2))

    assert viscous.viscosities == (Fraction(1, 2), 0)
    assert fluids.fluid_residuals(chart, state, viscous).is_zero()
    assert fluids.fluid_residuals(chart, state).momentum == [-4, 0, 0]


def test_couette_and_taylor_green_satisfy_viscous_residuals() -> None:
    chart = fluids.Geometry.cartesian_2d("t", "x", "y")
    flows = [fluids.plane_couette(chart, 2, 3), fluids.taylor_green(chart, 1, 1, 2, 1)]

    for flow in flows:
        state = fluids.FluidState(
            flow.velocity, 2, fluids.PressureLaw.incompressible(flow.pressure)
        )
        assert fluids.fluid_residuals(chart, state, fluids.Stress.newtonian(1)).is_zero()


def test_compressible_viscous_heating_and_variable_coefficients() -> None:
    chart = fluids.Geometry.cartesian_2d("t", "x", "y")
    state = fluids.FluidState(["y", 0, 0], 2, fluids.PressureLaw.ideal_gas(1, 2))
    shear = parse("1 + y^2")

    residual = fluids.fluid_residuals(chart, state, fluids.Stress.newtonian(shear))

    assert residual.continuity.is_zero()
    assert residual.momentum == [parse("-2*y"), 0, 0]
    assert (residual.pressure + shear).expand().is_zero()


def test_cartesian_vorticity_cylindrical_divergence_and_fluid_validation() -> None:
    planar = fluids.Geometry.cartesian_2d("t", "x", "y")
    cylindrical = fluids.Geometry.axisymmetric("t", "r", "z")

    assert planar.curl(["-y", "x", 0]) == [0, 0, 2]
    assert (cylindrical.divergence(["r", 0, 0]) - 2).is_zero()
    with pytest.raises(ValueError, match="distinct"):
        fluids.Geometry.cartesian_2d("t", "x", "x")
    with pytest.raises(TypeError):
        planar.gradient(cast(Expr, object()))
    with pytest.raises(ValueError, match="positive"):
        fluids.plane_poiseuille(planar, 0, 1, 1)


def test_beltrami_helicity_and_vorticity_balance() -> None:
    chart = fluids.Geometry.cartesian_3d("t", "x", "y", "z")
    exact = fluids.beltrami(chart, 1, 1)
    state = fluids.FluidState(exact.velocity, 1, fluids.PressureLaw.incompressible(exact.pressure))
    balance = fluids.kinetic_helicity_balance(chart, state.velocity, exact.pressure)

    assert fluids.fluid_residuals(chart, state).is_zero()
    assert fluids.vorticity_residual(chart, state) == [0, 0, 0]
    assert balance.density == fluids.kinetic_helicity(chart, state.velocity)
    assert balance.residual(chart).is_zero()


def test_magnetic_helicity_uses_gauge_flux_and_local_source() -> None:
    chart = fluids.Geometry.cartesian_3d("t", "x", "y", "z")
    potential = ["t*y", "t*z", "t*x"]
    magnetic = chart.curl(potential)
    balance = fluids.magnetic_helicity_balance(chart, potential, "x^2 + y*z")

    assert balance.density == fluids.magnetic_helicity(potential, magnetic)
    assert not balance.source.is_zero()
    assert balance.residual(chart).is_zero()


def test_alfven_wave_satisfies_only_ideal_mhd() -> None:
    chart = fluids.Geometry.cartesian_3d("t", "x", "y", "z")
    exact = fluids.alfven_wave(chart, 2, 3, 1, 1, 4)
    law = fluids.PressureLaw.incompressible(exact.flow.pressure)
    state = fluids.FluidState(exact.flow.velocity, 1, law)

    ideal = fluids.mhd_residuals(chart, state, exact.magnetic_field, 1)
    resistive = fluids.mhd_residuals(chart, state, exact.magnetic_field, 1, diffusivity=1)
    helicity = fluids.cross_helicity_balance(state.velocity, exact.magnetic_field, 0)

    assert ideal.is_zero()
    assert ideal.fluid.is_zero() and ideal.magnetic_divergence.is_zero()
    assert not resistive.induction[0].is_zero()
    assert helicity.density == fluids.cross_helicity(state.velocity, exact.magnetic_field)
    assert helicity.residual(chart).is_zero()
    with pytest.raises(ValueError, match="nonnegative"):
        fluids.mhd_residuals(chart, state, exact.magnetic_field, 1, diffusivity=-1)


def test_resistive_mhd_converts_magnetic_energy_into_heat() -> None:
    chart = fluids.Geometry.cartesian_3d("t", "x", "y", "z")
    envelope = parse("exp(-t)")
    magnetic = [envelope * parse("sin(z)"), envelope * parse("cos(z)"), 0]
    gas = fluids.PressureLaw.ideal_gas(1 - Fraction(1, 4) * envelope * envelope, 2)
    state = fluids.FluidState([0, 0, 0], 7, gas)

    residual = fluids.mhd_residuals(chart, state, magnetic, 2, diffusivity=1)
    energy = fluids.ideal_gas_mhd_energy_balance(chart, state, magnetic, 2, diffusivity=1)

    assert residual.is_zero()
    assert energy.density.subs({"t": 0, "z": 0}).simplify() == 1
    assert energy.residual(chart).is_zero()


def test_solovev_equilibrium_satisfies_grad_shafranov() -> None:
    chart = fluids.Geometry.axisymmetric("t", "r", "z")
    parameters = fluids.SolovevParameters(2, 1, Fraction(1, 16), 1, 5, -6, 3)
    equilibrium = fluids.solovev(chart, parameters)

    def residual(pressure_prime: Expr) -> Expr:
        return fluids.grad_shafranov_residual(
            chart,
            equilibrium.poloidal_flux,
            pressure_prime,
            equilibrium.toroidal_times_prime,
            parameters.permeability,
        )

    assert residual(equilibrium.pressure_prime).is_zero()
    assert (residual(parse("0")) - parse("(1/2)*r^2")).is_zero()
    assert (equilibrium.safety_factor_axis - Fraction(-3, 2)).is_zero()
    assert (equilibrium.beta_axis - Fraction(10, 3)).is_zero()
    with pytest.raises(ValueError, match="axisymmetric"):
        fluids.solovev(fluids.Geometry.cartesian_2d("t", "r", "z"), parameters)


def test_isotropic_parameter_and_stiffness_round_trips() -> None:
    lame = elasticity.LameParameters("2", parse("3"))
    engineering = lame.to_young_poisson()
    stiffness = lame.stiffness()

    assert engineering.young_modulus == Fraction(36, 5)
    assert engineering.poisson_ratio == Fraction(1, 5)
    assert engineering.to_lame() == lame
    assert elasticity.Stiffness.from_voigt(stiffness.voigt) == stiffness
    assert elasticity.Stiffness.from_tensor(stiffness.tensor) == stiffness
    assert elasticity.Stiffness.from_kelvin_mandel(stiffness.kelvin_mandel) == stiffness
    with pytest.raises(ValueError, match="zero denominator"):
        elasticity.YoungPoissonParameters(3, Fraction(1, 2)).to_lame()


def test_crystal_stiffness_family_voigt_ordering() -> None:
    hexagonal = elasticity.TransverselyIsotropicElasticity(9, 3, 2, 8, 7).stiffness()
    orthorhombic = elasticity.OrthotropicElasticity([9, 10, 11], [1, 2, 3], [4, 5, 6]).stiffness()

    assert hexagonal.voigt[0] == [9, 3, 2, 0, 0, 0]
    assert hexagonal.voigt[5][5] == 3
    assert orthorhombic.voigt[1] == [1, 10, 3, 0, 0, 0]
    assert [orthorhombic.voigt[i][i] for i in range(3, 6)] == [4, 5, 6]


def test_elastic_compliance_recovers_strain_and_engineering_shear_factors() -> None:
    stiffness = elasticity.CubicElasticity(8, 2, 3).stiffness()
    compliance = stiffness.compliance()
    strain = [[1, Fraction(1, 2), 0], [Fraction(1, 2), 0, 0], [0, 0, 0]]

    stress = stiffness.stress(strain)

    assert stress == [[8, 3, 0], [3, 2, 0], [0, 0, 2]]
    assert compliance.strain(stress) == strain
    assert compliance.voigt[5][5] == Fraction(1, 3)
    assert compliance.tensor[0][1][0][1] == Fraction(1, 12)
    assert all(
        term.is_zero()
        for plane in stiffness.compliance_residual(compliance)
        for row in plane
        for line in row
        for term in line
    )


def test_christoffel_acoustic_modes_and_cubic_born_criteria() -> None:
    cubic = elasticity.CubicElasticity(4, 1, 2)
    d100 = elasticity.CubicDirection.D100
    d110 = elasticity.CubicDirection.D110

    assert cubic.stiffness().christoffel(d100.miller_indices()) == [[4, 0, 0], [0, 2, 0], [0, 0, 2]]
    assert cubic.born_margins() == [2, 3, 6]
    assert cubic.born_stability() is True
    assert elasticity.CubicElasticity("C11", 1, 2).born_stability() is None
    assert elasticity.CubicElasticity(4, 1, 0).born_stability() is False
    modes = cubic.acoustic_modes(d110)
    assert [mode.eigenvalue for mode in modes] == [Fraction(9, 2), Fraction(3, 2), 2]
    assert [mode.polarization for mode in modes] == [[1, 1, 0], [1, -1, 0], [0, 0, 1]]


def test_navier_cauchy_differentiates_inhomogeneous_stress_flux() -> None:
    stiffness = elasticity.LameParameters("x", 0).stiffness()
    force = [0, 0, 0]
    coordinates = ["x", "y", "z"]

    assert stiffness.navier_cauchy_residual(["x", 0, 0], coordinates, "t", 1, force) == [-1, 0, 0]
    with pytest.raises(ValueError, match="distinct"):
        stiffness.navier_cauchy_residual([0, 0, 0], coordinates, "y", 1, force)


def test_elasticity_rejects_bad_tensor_inputs() -> None:
    matrix = [[0] * 6 for _ in range(6)]
    singular = elasticity.Stiffness.from_voigt(matrix)

    with pytest.raises(ValueError, match="singular"):
        singular.compliance()
    matrix[0][1] = 1
    with pytest.raises(ValueError, match="symmetry"):
        elasticity.Stiffness.from_voigt(matrix)
    with pytest.raises(TypeError):
        singular.christoffel(cast(list[Expr], ["x", 0, object()]))
    with pytest.raises(ValueError, match="length 3"):
        singular.christoffel([1, 0])


def test_plasma_cold_species_reports_signed_cyclotron_poles() -> None:
    electron = plasma.ColdSpecies(3, -2)
    assert electron.cyclotron_poles() == (2, -2)
    assert plasma.ColdSpecies(0, -2).cyclotron_poles() is None
    assert plasma.ColdSpecies(3, 0).cyclotron_poles() is None


def test_plasma_stix_parameters_and_tensor_use_the_signed_cyclotron_frequency() -> None:
    dielectric = plasma.StixDielectric(5, [plasma.ColdSpecies(3, -2)])
    assert dielectric.stix_parameters() == (
        Fraction(6, 7),
        Fraction(-2, 35),
        Fraction(22, 25),
    )
    tensor = dielectric.tensor()
    assert tensor[0][1] == Fraction(2, 35) * I
    assert tensor[1][0] == Fraction(-2, 35) * I
    assert tensor[2][2] == Fraction(22, 25)
    reversed_dielectric = plasma.StixDielectric(5, [plasma.ColdSpecies(3, 2)])
    assert reversed_dielectric.stix_parameters()[1] == Fraction(2, 35)


def test_plasma_cold_dielectric_rejects_zero_and_cyclotron_pole_frequencies() -> None:
    species = plasma.ColdSpecies(3, -2)
    with pytest.raises(ValueError, match="must be nonzero"):
        plasma.StixDielectric(0, [species])
    for pole in (2, -2):
        with pytest.raises(ValueError, match="cyclotron pole of species 0"):
            plasma.StixDielectric(pole, [species])


def test_plasma_symbolic_dielectric_retains_frequency_guards() -> None:
    omega = parse("w")
    dielectric = plasma.StixDielectric(omega, [plasma.ColdSpecies(3, -2)])
    a, _, _ = dielectric.appleton_hartree(1).coefficients()
    assert all(
        f"nonzero({denominator})" in a.conditions for denominator in (omega, omega - 2, omega + 2)
    )


def test_plasma_appleton_hartree_quadratic_roots_solve_the_determinant() -> None:
    dielectric = plasma.StixDielectric(5, [plasma.ColdSpecies(3, -2)])
    dispersion = dielectric.appleton_hartree(1)
    roots = dispersion.finite_roots()
    assert roots.kind == "quadratic"
    assert roots.linear is None
    assert roots.constant is None
    plus, minus = roots.plus, roots.minus
    assert plus is not None and plus == Fraction(32, 35)
    assert minus is not None and minus == Fraction(4, 5)
    assert dispersion.determinant(plus).is_zero()
    assert dispersion.determinant(minus).is_zero()


def test_plasma_cutoff_resonance_and_degenerate_cases_are_distinct() -> None:
    cutoff = plasma.StixDielectric(3, [plasma.ColdSpecies(12, 1)])
    x_mode = cutoff.mode(plasma.ColdMode.Extraordinary)
    numerator, denominator = x_mode.boundary_factors()
    assert numerator.is_zero()
    assert not denominator.is_zero()
    assert x_mode.n_squared().is_zero()

    resonance = plasma.StixDielectric(3, [plasma.ColdSpecies(8, 1)])
    x_mode = resonance.mode(plasma.ColdMode.Extraordinary)
    numerator, denominator = x_mode.boundary_factors()
    assert numerator == Fraction(-1, 9)
    assert denominator.is_zero()
    with pytest.raises(ValueError, match="undefined"):
        x_mode.n_squared()
    dispersion = resonance.appleton_hartree(0)
    a, b, _ = dispersion.coefficients()
    assert a.is_zero()
    assert b == Fraction(-1, 9)
    roots = dispersion.finite_roots()
    assert roots.kind == "linear"
    assert roots.linear == Fraction(1, 9)
    assert roots.plus is None
    assert roots.minus is None
    assert roots.constant is None

    degenerate = plasma.StixDielectric(3, [plasma.ColdSpecies(9, 0)]).mode(
        plasma.ColdMode.Extraordinary
    )
    numerator, denominator = degenerate.boundary_factors()
    assert numerator.is_zero()
    assert denominator.is_zero()
    with pytest.raises(ValueError, match="undefined"):
        degenerate.n_squared()
    constant_roots = (
        plasma.StixDielectric(3, [plasma.ColdSpecies(9, 0)]).appleton_hartree(0).finite_roots()
    )
    assert constant_roots.kind == "constant"
    constant = constant_roots.constant
    assert constant is not None and constant.is_zero()


@pytest.mark.parametrize(
    ("mode", "cos_theta", "expected"),
    [
        (plasma.ColdMode.RightHand, 1, Fraction(4, 5)),
        (plasma.ColdMode.LeftHand, 1, Fraction(32, 35)),
        (plasma.ColdMode.Ordinary, 0, Fraction(22, 25)),
        (plasma.ColdMode.Extraordinary, 0, Fraction(64, 75)),
    ],
)
def test_plasma_polarized_modes_match_the_decoupled_relations(
    mode: plasma.ColdMode,
    cos_theta: int,
    expected: Fraction,
) -> None:
    dielectric = plasma.StixDielectric(5, [plasma.ColdSpecies(3, -2)])
    assert dielectric.mode(mode).n_squared() == expected
    assert dielectric.appleton_hartree(cos_theta).determinant(expected).is_zero()


def test_plasma_cold_mode_variants_are_distinct_named_values() -> None:
    assert plasma.ColdMode.Ordinary == plasma.ColdMode.Ordinary
    assert plasma.ColdMode.Ordinary != plasma.ColdMode.Extraordinary
    assert repr(plasma.ColdMode.RightHand) == "ColdMode.RightHand"


def test_plasma_reprs_identify_runtime_values() -> None:
    species = plasma.ColdSpecies(3, -2)
    dielectric = plasma.StixDielectric(5, [species])
    roots = dielectric.appleton_hartree(1).finite_roots()

    assert repr(species).startswith("ColdSpecies(")
    assert "plasma_frequency_squared" in repr(species)
    assert repr(dielectric).startswith("StixDielectric(S=")
    assert "kind='quadratic'" in repr(roots)


def test_plasma_friedrichs_polynomial_matches_the_mhd_wave_matrix() -> None:
    u = parse("u")
    dispersion = plasma.FriedrichsDispersion(3, 4, 1, 4)
    expected = (u - 36) * ((u - 116) * (u - 9) - 144)
    assert dispersion.polynomial(u).expand() == expected.expand()
    branches = dispersion.branches()
    assert isinstance(branches, plasma.MhdBranches)
    assert dispersion.polynomial(branches.alfven_squared).is_zero()


@pytest.mark.parametrize(
    ("k_parallel", "k_perpendicular", "expected"),
    [
        (3, 0, (36, 36, 9)),
        (0, 4, (0, 80, 0)),
        (0, 0, (0, 0, 0)),
    ],
)
def test_plasma_friedrichs_branches_keep_physical_multiplicities(
    k_parallel: int,
    k_perpendicular: int,
    expected: tuple[int, int, int],
) -> None:
    dispersion = plasma.FriedrichsDispersion(k_parallel, k_perpendicular, 1, 4)
    branches = dispersion.branches()
    assert (
        branches.alfven_squared,
        branches.fast_squared,
        branches.slow_squared,
    ) == expected
    for value in (
        branches.alfven_squared,
        branches.fast_squared,
        branches.slow_squared,
    ):
        assert dispersion.polynomial(value).is_zero()


def test_plasma_landau_z_matches_the_erfc_contour_representation() -> None:
    z = parse("z")
    root_pi = parse("Pi()") ** Fraction(1, 2)
    assert plasma.landau_z_at_zero() == I * root_pi
    expected = I * root_pi * exp(-(z**2)) * erfc(-I * z)
    assert plasma.landau_z(z) == expected


def test_plasma_landau_ode_rhs_matches_the_first_order_identity() -> None:
    z = parse("z")
    value = plasma.landau_z(z)
    assert plasma.landau_z_ode_rhs(z, value) == -2 * (1 + z * value)


def test_plasma_landau_taylor_coefficients_follow_the_global_recurrence() -> None:
    c0 = plasma.landau_z_at_zero()
    assert plasma.landau_z_taylor_coefficients(6) == [
        c0,
        -2,
        -c0,
        Fraction(4, 3),
        c0 / 2,
        Fraction(-8, 15),
    ]


def test_plasma_landau_poincare_coefficients_are_the_algebraic_part() -> None:
    assert plasma.landau_z_poincare_coefficients(4) == [
        -1,
        Fraction(-1, 2),
        Fraction(-3, 4),
        Fraction(-15, 8),
    ]


def test_plasma_maxwellian_dielectric_uses_the_landau_contour() -> None:
    z = parse("z")
    q = Fraction(1, 5)
    expected = 1 + (1 + z * plasma.landau_z(z)) / q**2
    assert plasma.maxwellian_longitudinal_dielectric(z, q) == expected
    with pytest.raises(ValueError, match="undefined"):
        plasma.maxwellian_longitudinal_dielectric(z, 0)


def test_plasma_langmuir_approximation_keeps_the_thermal_exponent_shift() -> None:
    result = plasma.LangmuirApproximation.weakly_damped(2, Fraction(1, 5))
    assert result.real_frequency_squared == Fraction(112, 25)
    prefactor = (parse("Pi()") / 8) ** Fraction(1, 2)
    assert result.damping_rate == -250 * prefactor * exp(-14)
    with pytest.raises(ValueError, match="undefined"):
        plasma.LangmuirApproximation.weakly_damped(2, 0)


def _symbol(name: str) -> Expr:
    return parse('"' + name + '"')


def _matches(actual: Expr, expected: Expr | int | Fraction) -> bool:
    return (actual - expected).expand().simplify().is_zero()


def _matrix_is_zero(matrix: list[list[Expr]]) -> bool:
    return all(entry.is_zero() for row in matrix for entry in row)


def test_integrable_evolution_jet_derivatives_and_joint_prolongation() -> None:
    u = integrable_pde.EvolutionJet("u")
    assert u.dx(u.at(1)) == u.at(2)
    assert _matches(
        u.dx(u.at(0) * u.at(1)),
        u.at(1) * u.at(1) + u.at(0) * u.at(2),
    )

    v = integrable_pde.EvolutionJet("v")
    rhs = u.at(0) * v.at(1)
    actual = u.dt_with(u.at(1), rhs, lambda expression: u.dx(expression) + v.dx(expression))
    assert _matches(actual, u.at(1) * v.at(1) + u.at(0) * v.at(2))


def test_integrable_differential_operator_leibniz_and_kdv_lax_pair() -> None:
    u = integrable_pde.EvolutionJet("u")
    derivative = integrable_pde.DifferentialOperator([0, 0, 1])
    product = integrable_pde.DifferentialOperator([u.at(0)])
    assert derivative.commutator(product, u.dx).coefficients == [u.at(2), 2 * u.at(1)]

    pair = integrable_pde.kdv_lax_pair(u)
    spectral, evolution = pair.operators()
    assert spectral.coefficients == [u.at(0), 0, 1]
    assert evolution.coefficients == [-3 * u.at(1), -6 * u.at(0), 0, -4]
    u_t = parse("u_t")
    assert pair.residual(u_t).coefficients == [integrable_pde.kdv_residual(u, u_t)]
    assert pair.residual(-integrable_pde.kdv_residual(u, 0)).is_zero()
    assert not pair.residual(0).is_zero()

    rhs = -integrable_pde.kdv_residual(u, 0)
    assert spectral.lax_residual_with(evolution, u.dx, lambda e: u.dt(e, rhs)).is_zero()


def test_integrable_boussinesq_and_miura_identities() -> None:
    u = integrable_pde.EvolutionJet("u")
    w = integrable_pde.EvolutionJet("w")
    pair = integrable_pde.boussinesq_lax_pair(u, w)
    u_t = 2 * w.at(1) - u.at(2)
    w_t = w.at(2) - Fraction(2, 3) * (u.at(3) + u.at(0) * u.at(1))
    assert pair.residual(u_t, w_t).is_zero()
    assert pair.residual(u_t, w_t + 1).coefficients == [1]
    with pytest.raises(ValueError):
        integrable_pde.boussinesq_lax_pair(u, u)

    v = integrable_pde.EvolutionJet("v")
    v_t = parse("a") * v.at(4) + v.at(0) * v.at(1)
    assert not integrable_pde.mkdv_residual(v, v_t).is_zero()
    assert integrable_pde.miura_defect(v, v_t).is_zero()
    assert _matches(
        integrable_pde.miura_transform(v),
        -v.at(0) * v.at(0) - v.at(1),
    )


def test_integrable_matrix_lax_pairs_recover_the_equations() -> None:
    q = integrable_pde.EvolutionJet("q")
    r = integrable_pde.EvolutionJet("r")
    z = parse("z")
    pair = integrable_pde.nls_lax_pair(z, q.at(0), r.at(0), q.at(1), r.at(1))
    q_rhs = I * (q.at(2) - 2 * q.at(0) * q.at(0) * r.at(0))
    r_rhs = -I * (r.at(2) - 2 * q.at(0) * r.at(0) * r.at(0))

    def dx(expression: Expr) -> Expr:
        return q.dx(expression) + r.dx(expression)

    residual = pair.residual(dx, lambda e: q.dt(e, q_rhs) + r.dt(e, r_rhs))
    assert _matrix_is_zero(residual)

    q_t, r_t = parse("q_t"), parse("r_t")
    off_shell = pair.residual(dx, lambda e: q.dt(e, q_t) + r.dt(e, r_t))
    assert off_shell[0][0].is_zero() and off_shell[1][1].is_zero()
    assert _matches(off_shell[0][1], q_t - q_rhs)
    assert _matches(off_shell[1][0], r_t - r_rhs)

    u = integrable_pde.EvolutionJet("u")
    mkdv = integrable_pde.mkdv_lax_pair(z, u.at(0), u.at(1), u.at(2))
    nonlinearity = 6 * u.at(0) * u.at(0) * u.at(1)
    mkdv_residual = mkdv.residual(u.dx, lambda e: u.dt(e, -u.at(3) + nonlinearity))
    assert _matrix_is_zero(mkdv_residual)
    defect = -2 * nonlinearity
    wrong = mkdv.residual(u.dx, lambda e: u.dt(e, -u.at(3) - nonlinearity))
    assert _matches(wrong[0][1], defect) and _matches(wrong[1][0], defect)

    us, ux = parse("u"), parse("u_x")
    sine_gordon = integrable_pde.sine_gordon_lax_pair(z, us, ux)
    curvature = sine_gordon.residual(
        lambda e: e.diff(us) * ux,
        lambda e: e.diff(ux) * parse("sin(u)"),
    )
    assert _matrix_is_zero(curvature)
    with pytest.raises(ValueError):
        integrable_pde.sine_gordon_lax_pair(0, us, ux)

    p, p_previous = parse("p"), parse("p_previous")
    q0, q_previous, q_next = parse("q"), parse("q_previous"), parse("q_next")
    incoming = exp(q_previous - q0)
    outgoing = exp(q0 - q_next)
    toda = integrable_pde.toda_lax_pair(z, p, p_previous, incoming)
    next_time = integrable_pde.toda_time_matrix(z, p, outgoing)
    force = incoming - outgoing

    def dt(entry: Expr) -> Expr:
        return entry.diff(q_previous) * p_previous + entry.diff(q0) * p + entry.diff(p) * force

    assert _matrix_is_zero(toda.lattice_residual(next_time, dt))
    unshifted = toda.lattice_residual(toda.time, dt)
    assert _matches(unshifted[0][0], -force)


def test_integrable_kdv_solitons_and_darboux_dressing() -> None:
    x, t = parse("x"), parse("t")
    one = integrable_pde.kdv_one_soliton(1, 0, x, t)
    assert integrable_pde.kdv_tau_residual(one.tau, x, t).is_zero()
    assert not one.field.is_zero()

    two = integrable_pde.kdv_two_soliton([(1, 0), (2, 0)], x, t)
    assert integrable_pde.kdv_tau_residual(two.tau, x, t).is_zero()

    seed = parse("exp(x - 16*t)") + parse("exp(-x + 16*t)")
    spectral, temporal = integrable_pde.kdv_seed_residuals(2, seed, 3, x, t)
    assert spectral.is_zero() and temporal.is_zero()
    dressed = integrable_pde.kdv_darboux(2, seed, x)
    assert not dressed.is_zero()

    crum = integrable_pde.kdv_crum_two(0, [x, x**2], x)
    assert _matches(crum, -4 / x**2)
    with pytest.raises(ValueError):
        integrable_pde.kdv_darboux(0, 0, x)
    with pytest.raises(ValueError):
        integrable_pde.kdv_one_soliton(1, 0, x, x)


def test_integrable_sine_gordon_solitons_and_bianchi() -> None:
    x, t = parse("x"), parse("t")
    tangent = integrable_pde.sine_gordon_one_soliton_tangent(3, 2, x, t)
    assert integrable_pde.sine_gordon_residual(tangent, x, t).is_zero()
    for residual in integrable_pde.sine_gordon_backlund_residuals(0, tangent, 3, x, t):
        assert residual.is_zero()
    angle = integrable_pde.sine_gordon_angle(tangent)
    assert _matches(angle.diff(x), 12 * tangent / (1 + tangent * tangent))

    two = integrable_pde.sine_gordon_two_soliton_tangent([(1, 0), (2, 0)], x, t)
    assert integrable_pde.sine_gordon_residual(two, x, t).is_zero()
    assert _matches(integrable_pde.sine_gordon_bianchi(1, 1, -1, 1, 2), -1)
    with pytest.raises(ValueError):
        integrable_pde.sine_gordon_one_soliton_tangent(0, 0, x, t)
    with pytest.raises(ValueError):
        integrable_pde.sine_gordon_two_soliton_tangent([(1, 0), (-1, 1)], x, t)


def test_integrable_magri_hierarchy_conservation_laws() -> None:
    u = integrable_pde.EvolutionJet("u")
    currents = integrable_pde.kdv_hierarchy(u)
    assert len(currents) == 5
    assert currents[0].density == u.at(0)
    assert _matches(currents[0].flux, u.at(2) + 3 * u.at(0) * u.at(0))
    assert _matches(currents[1].density, u.at(0) * u.at(0))
    for index, current in enumerate(currents):
        assert current.conservation_residual().is_zero(), index
        assert current.variational_residual().is_zero(), index

    for first, second in zip(currents, currents[1:]):
        gradient = first.variational_gradient
        d_gradient = u.dx(gradient)
        second_poisson = u.dx(u.dx(d_gradient)) + 4 * u.at(0) * d_gradient + 2 * u.at(1) * gradient
        assert (u.dx(second.variational_gradient) - second_poisson).expand().is_zero()


def test_integrable_painleve_kdv_balance_and_recurrence() -> None:
    terms = [
        integrable_pde.DifferentialMonomial(Fraction(6), [0, 1]),
        integrable_pde.DifferentialMonomial(1, [3]),
    ]
    balances = integrable_pde.analyze_kruskal_poles(terms, 6)
    assert len(balances) == 1
    balance = balances[0]
    assert balance.power() == Fraction(-2)
    assert balance.dominant_exponent() == Fraction(-5)
    assert balance.has_nonrational_amplitudes() is False

    leading = balance.leading_polynomial()
    assert leading.degree() == 2
    assert leading.coeff("a", 2) == -12
    assert leading.coeff("a", 1) == -24

    branches = balance.branches()
    assert len(branches) == 1
    branch = branches[0]
    assert branch.amplitude() == Fraction(-2)
    assert branch.rational_resonances() == [Fraction(-1), Fraction(4), Fraction(6)]
    assert branch.has_nonrational_resonances() is False
    resonances = branch.resonance_polynomial()
    assert resonances.degree() == 3
    assert resonances.coeff("r", 2) == -9
    assert resonances.coeff("r", 1) == 14
    assert resonances.coeff("r", 0) == 24

    compatibility = branch.compatibility()
    assert compatibility.kind == "compatible"
    coefficients = compatibility.coefficients
    assert coefficients is not None and len(coefficients) == 7
    expected = [
        -2,
        0,
        Fraction(1, 6) * _symbol("xi[1]"),
        0,
        _symbol("a4[0]"),
        Fraction(1, 36) * _symbol("xi[2]"),
        _symbol("a6[0]"),
    ]
    for actual, wanted in zip(coefficients, expected):
        assert _matches(actual, wanted)
    assert compatibility.resonance is None
    assert compatibility.residual is None
    assert compatibility.exclusion is None


def test_integrable_painleve_obstructions_and_exclusions() -> None:
    burgers = integrable_pde.analyze_kruskal_poles(
        [
            integrable_pde.DifferentialMonomial(6, [1, 0]),
            integrable_pde.DifferentialMonomial(1, [3]),
            integrable_pde.DifferentialMonomial(1, [2]),
        ],
        6,
    )
    obstruction = burgers[0].branches()[0].compatibility()
    assert obstruction.kind == "obstructed"
    assert obstruction.resonance == 6
    assert obstruction.residual is not None
    assert _matches(
        obstruction.residual,
        8 * _symbol("a4[0]") + Fraction(3, 10) * _symbol("xi[2]") + Fraction(1, 9375),
    )
    assert obstruction.coefficients is None and obstruction.exclusion is None

    nonrational = integrable_pde.analyze_kruskal_poles(
        [
            integrable_pde.DifferentialMonomial(-5, [0, 0, 1]),
            integrable_pde.DifferentialMonomial(1, [1, 1]),
            integrable_pde.DifferentialMonomial(1, [3]),
        ],
        12,
    )
    positive = nonrational[0].branches()[1]
    assert positive.has_nonrational_resonances() is True
    excluded = positive.compatibility()
    assert excluded.kind == "not_checked"
    assert excluded.exclusion is not None
    assert excluded.exclusion.kind == "noninteger_resonance"

    limited = integrable_pde.analyze_kruskal_poles(
        [
            integrable_pde.DifferentialMonomial(Fraction(3, 2), [0, 1]),
            integrable_pde.DifferentialMonomial(Fraction(1, 2), [1, 0]),
            integrable_pde.DifferentialMonomial(1, [3]),
            integrable_pde.DifferentialMonomial(1, [4]),
            integrable_pde.DifferentialMonomial(-1, [4]),
        ],
        5,
    )
    exclusion = limited[0].branches()[0].compatibility()
    assert exclusion.kind == "not_checked"
    assert exclusion.exclusion is not None
    assert exclusion.exclusion.kind == "index_limit"
    assert exclusion.exclusion.highest == 6
    assert exclusion.exclusion.limit == 5

    fractional = integrable_pde.analyze_kruskal_poles(
        [
            integrable_pde.DifferentialMonomial(105, [0, 0, 0]),
            integrable_pde.DifferentialMonomial(8, [3]),
        ],
        8,
    )
    assert fractional[0].power() == Fraction(-3, 2)
    for branch in fractional[0].branches():
        reason = branch.compatibility().exclusion
        assert reason is not None and reason.kind == "fractional_leading_power"

    irrational = integrable_pde.analyze_kruskal_poles(
        [
            integrable_pde.DifferentialMonomial(-3, [0, 0, 1]),
            integrable_pde.DifferentialMonomial(1, [3]),
        ],
        6,
    )
    assert irrational[0].has_nonrational_amplitudes() is True
    assert irrational[0].branches() == []

    degenerate = integrable_pde.analyze_kruskal_poles(
        [
            integrable_pde.DifferentialMonomial(1, [2, 2]),
            integrable_pde.DifferentialMonomial(2, [0, 0, 2]),
            integrable_pde.DifferentialMonomial(1, [0, 0, 0, 0]),
        ],
        8,
    )
    branch = degenerate[0].branches()[0]
    assert branch.resonance_polynomial().to_expr().is_zero()
    assert branch.rational_resonances() == []
    reason = branch.compatibility().exclusion
    assert reason is not None and reason.kind == "nonprincipal_spectrum"

    with pytest.raises(ValueError):
        integrable_pde.DifferentialMonomial(parse("c"), [3])
    with pytest.raises(ValueError):
        integrable_pde.analyze_kruskal_poles([integrable_pde.DifferentialMonomial(1, [0, 1])], 8)


def test_integrable_callback_errors_reach_python_unchanged() -> None:
    u = integrable_pde.EvolutionJet("u")
    operator = integrable_pde.DifferentialOperator([0, 1])
    potential = integrable_pde.DifferentialOperator([u.at(0)])

    def broken_derivative(expression: Expr) -> Expr:
        raise RuntimeError(f"cannot derive {expression}")

    with pytest.raises(RuntimeError, match="cannot derive"):
        operator.compose(potential, broken_derivative)
    with pytest.raises(TypeError, match="callable"):
        operator.compose(potential, cast(Callable[[Expr], Expr], None))
