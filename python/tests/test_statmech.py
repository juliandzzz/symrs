"""Exact statistical-mechanics identities and Python boundary checks."""

from __future__ import annotations

from fractions import Fraction
from importlib import import_module

import pytest
from symrs import E, rational, sde
from symrs.statmech import integrable, noneq, rg


def test_statmech_namespaces_are_importable() -> None:
    assert import_module("symrs.statmech.integrable") is integrable
    assert import_module("symrs.statmech.rg") is rg
    assert import_module("symrs.statmech.noneq") is noneq


@pytest.mark.parametrize("model", [integrable.VertexModel.Xxx, integrable.VertexModel.Xxz])
def test_vertex_operator_commutation_and_dense_hamiltonian(model: integrable.VertexModel) -> None:
    assert model.verify_yang_baxter()
    assert len(model.r_matrix()) == 4
    assert model.verify_transfer_commutation(3)
    assert [len(row) for row in model.transfer_matrix(3)] == [8] * 8
    assert len(model.logarithmic_derivative(2)) == 4
    hamiltonian = model.hamiltonian(2)
    assert all(entry.is_zero() for entry in hamiltonian[0])
    assert hamiltonian[1][2].as_rational() == 2


def test_generic_yang_baxter_accepts_eight_vertex_weights_and_reports_defects() -> None:
    # I + x (X tensor X) has eight nonzero weights; all three embeddings commute.
    eight = [[1, 0, 0, "x"], [0, 1, "x", 0], [0, "x", 1, 0], ["x", 0, 0, 1]]
    assert integrable.verify_yang_baxter(eight, eight, eight) is None

    z_left = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1, 0], [0, 0, 0, -1]]
    identity = [[int(i == j) for j in range(4)] for i in range(4)]
    defect = integrable.verify_yang_baxter(eight, z_left, identity)
    assert defect is not None
    assert defect.input == (0, 0, 0)
    assert defect.output == (1, 1, 0)
    assert defect.residual == E("2*x")


def test_bethe_equations_distinguish_regular_roots_from_poles() -> None:
    d = E(1)
    forward = integrable.two_body_scattering(d, "3", 2)
    backward = integrable.two_body_scattering(d, 2, 3)
    assert forward.value().as_rational() == -3
    assert (forward.value() * backward.value()).as_rational() == 1
    pole = integrable.two_body_scattering(d, 2, Fraction(3, 2))
    assert pole.denominator.is_zero()
    with pytest.raises(ValueError):
        pole.value()

    regular = integrable.periodic_equations(6, d, [1, -1])
    singular = integrable.periodic_equations(6, 0, [1, -1])
    assert all(residual.is_zero() for residual in regular.residuals)
    assert singular.residuals == regular.residuals
    assert not any(factor.is_zero() for factor in regular.nonzero_factors)
    assert any(factor.is_zero() for factor in singular.nonzero_factors)
    assert integrable.regular_energy(d, [1, -1]).as_rational() == -4
    assert integrable.periodic_equations(4, d, []).residuals == []


def test_bethe_strings_and_bound_state_threshold() -> None:
    xxx = integrable.xxx_string(13, 3)
    assert xxx.rapidities == [E(15), E(13), E(11)]
    assert xxx.momentum.value().as_rational() == Fraction(8, 5)
    assert xxx.energy.value().as_rational() == Fraction(3, 40)
    assert integrable.xxx_rapidity_momentum(2).value().as_rational() == 3
    assert integrable.xxx_string_scattering(10, 1, 1).value().as_rational() == Fraction(2, 3)

    xxz = integrable.xxz_string(13, 2, 3)
    assert xxz.rapidities == [E(52), E(13), E(Fraction(13, 4))]
    assert xxz.momentum.value().as_rational() == Fraction(103, 5)
    assert integrable.xxz_rapidity_momentum(13, 2).value().as_rational() == Fraction(25, 11)
    assert integrable.xxz_string_scattering(13, 3, 2, 1, 1).value().as_rational() == Fraction(1, 49)

    bound = integrable.two_magnon_bound_state(0, 1)
    assert bound is not None
    assert (bound.energy, bound.decay_ratio_squared) == (Fraction(-1), Fraction(1, 2))
    assert integrable.two_magnon_bound_state(1, 1) is None


def test_finite_chain_gap_spectra_match_independent_diagonalization() -> None:
    delta = Fraction(3, 2)
    blocks = integrable.six_site_gap_matching(delta)
    assert [block.momentum.mode for block in blocks] == list(range(6))
    assert [len(block.gap_basis) for block in blocks] == [4, 3, 3, 4, 3, 3]
    polynomial = [Fraction(1)]
    for block in blocks:
        coefficients = block.energy_polynomial
        product = [Fraction(0)] * (len(coefficients) + len(polynomial) - 1)
        for i, left in enumerate(polynomial):
            for j, right in enumerate(coefficients):
                product[i + j] += left * right
        polynomial = product
    assert polynomial == integrable.exact_diagonalization(6, 3, delta)

    families = integrable.small_chain_solutions(6, 3, 1)
    assert sum(len(family.energy_polynomial) - 1 for family in families) == 20
    assert any(family.wave.kind == "singular_xxx_triple" for family in families)
    assert any(family.wave.baxter_coefficients is not None for family in families)


def test_onsager_series_and_magnetization() -> None:
    high = integrable.high_temperature_series(8)
    low = integrable.low_temperature_series(8)
    assert (high[2], high[4], high[6]) == (Fraction(1), Fraction(3, 2), Fraction(7, 3))
    assert (low[2], low[4], low[6], low[8]) == (0, 1, 2, Fraction(9, 2))
    assert all(high[k] - low[k] == Fraction(2, k) for k in range(2, 9, 2))
    assert high[1::2] == low[1::2] == [Fraction(0)] * 4
    assert integrable.low_temperature_series(0) == [Fraction(0)]
    assert integrable.kramers_wannier_dual_weight("1/3") == Fraction(1, 2)
    assert integrable.kramers_wannier_dual_weight(Fraction(1, 2)) == Fraction(1, 3)
    assert integrable.kramers_wannier_dual_weight(1) == 0
    assert integrable.spontaneous_magnetization(1).is_zero()
    magnetization = integrable.spontaneous_magnetization("2")
    assert magnetization.without_conditions() == (
        rational(15, 16) ** Fraction(1, 8)
    ).without_conditions()


def test_rg_flow_exact_stability_and_real_fixed_points() -> None:
    flow = rg.RgFlow(["g"], ["g*(g-a)"])
    assert flow.couplings == ["g"]
    assert flow.beta_at(["a"]) == [E(0)]
    assert flow.stability_matrix() == [[E("2*g-a")]]
    assert flow.stability_matrix_at(["a"]) == [[E("a")]]
    linearization = flow.analyze_stability(["a"])
    assert linearization.characteristic_polynomial("omega") == E("omega-a")
    eigenvalues = linearization.eigenvalues("omega")
    assert eigenvalues == [(E("a"), 1)]
    points = flow.fixed_points({"a": 2})
    assert points.couplings == ["g"] and not points.is_unit_ideal
    assert [float(row[0]) for row in points.solutions] == pytest.approx([0.0, 2.0])


def test_wilson_fisher_and_cubic_epsilon_expansions() -> None:
    point = rg.wilson_fisher().coordinates[0]
    assert [c.subs({"n": 1}).as_rational() for c in point.coefficients] == [
        0,
        Fraction(1, 3),
        Fraction(17, 81),
    ]
    eta = rg.wilson_fisher_exponents().eta
    assert eta.to_expr("eps").subs({"n": 1, "eps": 1}).as_rational() == Fraction(1, 54)
    isotropic = rg.CubicBranch.Isotropic
    radial, anisotropy = rg.cubic_stability_exponents(isotropic)
    assert radial.coefficients == rg.wilson_fisher_omega().coefficients
    assert anisotropy.coefficients[2].subs({"n": 4}).as_rational() == Fraction(-1, 6)
    assert rg.cubic_crossover_threshold() == E("4-2*epsilon")
    assert len(rg.cubic_fixed_point(isotropic).coordinates) == 2
    assert rg.cubic_exponents(isotropic).eta.coefficients == eta.coefficients


def test_perturbative_profiles_in_their_native_normalizations() -> None:
    gross_neveu = rg.gross_neveu(4, "g", "eps", order=1)
    assert gross_neveu.beta == E("eps*g-3*g^2")
    assert gross_neveu.gamma_psi.is_zero()
    assert gross_neveu.gamma_phi == gross_neveu.gamma_mass == E("-7*g/2")
    potts = rg.potts(1, "g", "eps", order=1)
    assert potts.beta == E("-eps*g/2+7*g^3/4")
    assert potts.gamma_phi == E("-g^2/12")
    assert potts.gamma_mass_squared == E("-5*g^2/6")
    assert rg.cubic_profile(1, "u", 0, "eps").beta == [rg.on_profile(1, "u", "eps").beta[0], E(0)]


def test_landau_coexistence_and_tricritical_exponents() -> None:
    binodal = rg.LandauPotential.zero_field_coexistence(-4, 3)
    assert binodal.squared_jump == Fraction(1)
    potential = binodal.potential
    assert potential.controls == (Fraction(1), Fraction(0))
    for order_parameter in [-1, 0, 1]:
        assert potential.free_energy(order_parameter) == 0
        assert potential.equation_of_state(order_parameter) == 0
        assert potential.curvature(order_parameter) > 0
    assert binodal.melting_heat(2, (1, 0, 0)) == Fraction(1)
    exponents = rg.MeanFieldPoint.Tricritical.exponents()
    assert (exponents.alpha, exponents.beta, exponents.gamma, exponents.delta) == (
        Fraction(1, 2),
        Fraction(1, 4),
        Fraction(1),
        Fraction(5),
    )


def test_landau_wing_latent_heat_and_spinodal() -> None:
    a, b = Fraction(1, 2), Fraction(2)
    potential = rg.LandauPotential.wing_coexistence(Fraction(3, 2), a, b)
    assert potential.free_energy(a) == potential.free_energy(b)
    heat = potential.coexistence_heat(a, b, 2, (1, 0, 0))
    assert heat.entropy_jump == Fraction(-15, 8)
    assert heat.latent_heat == Fraction(-15, 4)
    assert heat.field_slope == Fraction(5, 4)
    spinodal = rg.LandauPotential.spinodal(-2, 1, a)
    assert spinodal.curvature(a) == 0
    assert spinodal.equation_of_state(a) == spinodal.controls[1]


def test_markov_stationary_master_equation_and_tilt() -> None:
    channel = noneq.JumpChannel(0, 1, Fraction(2), "3")
    chain = noneq.MarkovChain(2, [channel])
    assert channel.endpoints == (0, 1)
    assert chain.generator() == [[E(-2), E(2)], [E(3), E(-3)]]
    assert [p.as_rational() for p in chain.stationary_distribution()] == [Fraction(3, 5), Fraction(2, 5)]
    assert chain.detailed_balance() == noneq.DetailedBalance.Satisfied
    assert chain.stationary_entropy_production().total.is_zero()
    assert chain.tilted_generator(0, [(1, -1)], sojourn=[2, 5]) == chain.generator()
    tilted = chain.tilted_generator("z", [(1, -1)], sojourn=[2, 5])
    assert tilted[1][1] == E("5*z-3")
    assert tilted[0][1].subs({"z": 0}).simplify().as_rational() == 2


def test_parallel_channels_produce_schnakenberg_entropy_at_stationarity() -> None:
    chain = noneq.MarkovRing([(3, 1), (3, 1)]).chain
    assert len(chain.channels) == 2
    assert chain.detailed_balance() == noneq.DetailedBalance.Violated
    assert [p.as_rational() for p in chain.stationary_distribution()] == [Fraction(1, 2), Fraction(1, 2)]
    (term,) = chain.schnakenberg()
    assert term.cycle.steps == chain.cycle_basis()[0].steps
    assert term.current.as_rational() == 1
    assert term.contribution == term.affinity
    entropy = chain.stationary_entropy_production()
    assert entropy.total == entropy.medium == entropy.adiabatic == term.contribution
    assert entropy.system.is_zero() and entropy.nonadiabatic.is_zero()


@pytest.mark.parametrize("states", [2, 3])
def test_ring_scgf_and_rate_use_the_physical_branch(states: int) -> None:
    ring = noneq.MarkovRing([(3, 1)] * states)
    assert ring.tilted_generator(0) == ring.chain.generator()
    fugacity = E(2**states)
    assert ring.characteristic_polynomial(fugacity) == ring.characteristic_polynomial(
        ring.reflected_fugacity(fugacity)
    )
    spectral = ring.scgf_at_fugacity(fugacity)
    if states == 2:
        assert spectral.closed_form == E(Fraction(5, 2)) and spectral.coefficients is None
    else:
        assert spectral.closed_form is None and spectral.coefficients is not None
        assert len(spectral.coefficients) == 4
        assert float(spectral.isolate()) == pytest.approx(2.5)
    rate = ring.legendre_rate(Fraction(11, 2 * states), Fraction(5, 2))
    assert rate.fugacity_expression == fugacity
    if states == 2:
        assert rate.closed_form == rate.rate_expression
    else:
        assert rate.closed_form is None
        assert float(rate.saddle_scgf.isolate()) == pytest.approx(2.5)


def test_harmonic_work_and_point_mass() -> None:
    action = noneq.HarmonicAction
    drive = noneq.HarmonicDrive(3, 2, [action.shift(1), action.relax("1/2"), action.shift(2)])
    forward = drive.forward
    assert (forward.mean, forward.variance) == (Fraction(7), Fraction(14, 3))
    assert drive.reverse.variance == forward.variance
    assert drive.free_energy_change == 0
    assert forward.moment_generating_function(-3).as_rational() == 1
    assert forward.density_at(7) is not None and forward.mass_at(7) == 0
    assert drive.verify_jarzynski() and drive.verify_crooks()

    atom = noneq.HarmonicDrive(1, 1, []).forward
    assert atom.variance == 0 and atom.mass_at(0) == 1 and atom.mass_at(1) == 0
    assert atom.density_at(0) is None


def test_two_level_work_support_and_fluctuation_relations() -> None:
    drive = noneq.TwoLevelDrive("1/2", 2, 5, Fraction(1, 4))
    assert drive.forward.support == [Fraction(w) for w in (-2, 0, 3, 5)]
    assert drive.reverse.support == [Fraction(w) for w in (-5, -3, 0, 2)]
    assert drive.forward.probability(4).is_zero()
    assert drive.forward.moment_generating_function(0).as_rational() == 1
    assert drive.verify_jarzynski() and drive.verify_crooks()


def test_msrjd_and_fdt_use_existing_symbolic_sde() -> None:
    system = sde.SdeSystem.scalar("x", "t", "-6*x", 3)
    action = noneq.msrjd_integrand(system, ["v"], ["p"])
    assert (action - E("p*(v+6*x)-9*p^2/2")).expand().is_zero()
    fdt = noneq.check_equilibrium_fdt("tau", Fraction(3, 2), "3*exp(-6*tau)", "3*exp(-6*tau)/4")
    assert fdt.decision is True
    wrong = noneq.check_equilibrium_fdt("tau", 1, 1, 0)
    assert wrong.decision is False


def test_integrable_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        integrable.verify_yang_baxter([[1, 0]], [[1]], [[1]])
    with pytest.raises(ValueError):
        integrable.VertexModel.Xxx.transfer_matrix(1)
    with pytest.raises(ValueError):
        integrable.xxx_string(1, 0)
    gap_solutions = integrable.small_chain_solutions(6, 3, Fraction(3, 2))
    assert any(sol.wave.kind == "gap_triple" for sol in gap_solutions)
    with pytest.raises(ValueError):
        integrable.kramers_wannier_dual_weight(2)
    with pytest.raises(ValueError):
        integrable.spontaneous_magnetization("symbolic_s")


def test_rg_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        rg.RgFlow(["g", "g"], ["g", "g"])
    with pytest.raises(ValueError):
        rg.RgFlow(["g"], ["g"]).analyze_stability([1])
    with pytest.raises(ValueError):
        rg.potts(3, "g", "eps", order=4)
    with pytest.raises(ValueError):
        rg.LandauPotential(1, -1, 0, 0)
    with pytest.raises(TypeError):
        rg.LandauPotential("r", 1, 1, 0)


def test_nonequilibrium_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        noneq.MarkovChain(0, [])
    with pytest.raises(ValueError):
        noneq.JumpChannel(0, 1, -1, 1)
    chain = noneq.MarkovChain(2, [noneq.JumpChannel(0, 1, 1, 1)])
    with pytest.raises(ValueError):
        chain.tilted_generator(1, [])
    with pytest.raises(ValueError):
        chain.entropy_production([1, 1])
    with pytest.raises(ValueError):
        noneq.MarkovRing([(1, 1), (1, 1)]).scgf_at_fugacity(0)
    with pytest.raises(ValueError):
        noneq.TwoLevelDrive(1, 2, 3, "3/2")
    with pytest.raises(TypeError):
        noneq.HarmonicDrive(1, "k", [])
    with pytest.raises(ValueError):
        noneq.msrjd_integrand(sde.SdeSystem.scalar("x", "t", 0, 1), [1], [])
