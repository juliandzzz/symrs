"""Exact identities and Python boundary contracts for the native bio domains."""

from __future__ import annotations

from collections.abc import Callable
from fractions import Fraction
from importlib import import_module
from math import factorial
from typing import cast

import pytest
from symrs import E, Expr, simplify
from symrs.bio import biophysics, epidemiology, phylogenetics, popgen, systems


def test_bio_namespaces_are_importable() -> None:
    for name, namespace in [
        ("biophysics", biophysics),
        ("epidemiology", epidemiology),
        ("phylogenetics", phylogenetics),
        ("popgen", popgen),
        ("systems", systems),
    ]:
        assert import_module(f"symrs.bio.{name}") is namespace


def test_reversible_dna_generator_and_resolvent() -> None:
    model = phylogenetics.DnaModel.jc69(rate=2).build()
    assert [exact(value) for value in model.stationary] == [Fraction(1, 4)] * 4
    assert [[exact(value) for value in row] for row in model.generator()] == [
        [2 - 8 * (i == j) for j in range(4)] for i in range(4)
    ]
    assert all(value.is_zero() for row in model.balance_residuals() for value in row)
    assert [[exact(value) for value in row] for row in model.transition(0)] == [
        [int(i == j) for j in range(4)] for i in range(4)
    ]
    assert [[exact(value) for value in row] for row in model.transition_resolvent(2)] == [
        [Fraction(1 + (i == j), 10) for j in range(4)] for i in range(4)
    ]
    assert exact(model.expected_substitutions(3)) == 18
    with pytest.raises(ValueError):
        phylogenetics.DnaModel.jc69(-1).build()
    with pytest.raises(TypeError):
        phylogenetics.DnaModel.jc69(cast(int, object()))


def test_reversible_dna_families_agree_in_equal_weight_limit() -> None:
    weights = [1] * 4
    models = [
        phylogenetics.DnaModel.k80(1, 1),
        phylogenetics.DnaModel.f81(weights, 4),
        phylogenetics.DnaModel.hky85(weights, 1, 4),
        phylogenetics.DnaModel.tn93(weights, 4, 4, 4),
        phylogenetics.DnaModel.gtr(weights, [4] * 6),
    ]
    expected = phylogenetics.DnaModel.jc69(1).build().generator()
    assert all(model.build().generator() == expected for model in models)


def test_group_fourier_roundtrip_and_quartet_invariants() -> None:
    model = phylogenetics.GroupModel.Cfn
    assert model.states == 2
    fourier = model.forward([1, 2, Fraction(3, 2), 4])
    assert exact(fourier[0]) == Fraction(17, 2)
    assert [exact(value) for value in model.inverse(fourier)] == [1, 2, Fraction(3, 2), 4]
    split = phylogenetics.QuartetSplit.AbCd
    assert (
        phylogenetics.identifiable_cfn_split(
            [Fraction(1, 4)] + [Fraction(1, 8)] * 4 + [Fraction(1, 4)]
        )
        == split
    )
    assert phylogenetics.identifiable_cfn_split([Fraction(1, 4)] * 6) is None
    assert exact(split.monomial(model, [0, 0, 0, 0])) == 1
    assert split.monomial(model, [1, 0, 0, 0]).is_zero()
    limits = phylogenetics.GroebnerLimits(max_generators=20)
    assert limits.max_generators == 20
    invariants = split.invariants(
        phylogenetics.GroupModel.Jc69, [[0, 0, 0, 0], [1, 0, 0, 0]], limits
    )
    assert {p.to_expr() for p in invariants} == {E("q0000 - 1"), E("q1000")}
    with pytest.raises(ValueError):
        model.forward([1, 2, 3])


def test_pruning_preserves_kernel_orientation_and_model_width() -> None:
    leaf = phylogenetics.LikelihoodTree.leaf([0, 1])
    prior = [Fraction(1, 4), Fraction(3, 4)]
    branch = phylogenetics.LikelihoodTree.branch(
        [([[Fraction(1, 4), Fraction(3, 4)], [Fraction(1, 2), Fraction(1, 2)]], leaf)], states=2
    )
    assert branch.states == 2
    assert exact(branch.site_likelihood(prior)) == Fraction(9, 16)
    assert exact(phylogenetics.LikelihoodTree.branch([], states=2).site_likelihood(prior)) == 1
    dna_leaf = phylogenetics.LikelihoodTree.leaf([0, 0, 1, 0])
    assert dna_leaf.states == 4
    assert exact(dna_leaf.site_likelihood([Fraction(k, 10) for k in range(1, 5)])) == Fraction(
        3, 10
    )
    with pytest.raises(ValueError):
        phylogenetics.LikelihoodTree.branch([([[1, 0], [0, 1]], dna_leaf)], states=2)
    with pytest.raises(ValueError):
        phylogenetics.LikelihoodTree.leaf([0, 0, 1])


def test_diffusion_neutral_limits_and_impossible_conditioning() -> None:
    clock = popgen.FrequencyDiffusion.wright_fisher(10)
    assert exact(clock.variance_rate) == Fraction(1, 10)
    assert exact(popgen.FrequencyDiffusion.moran(10).variance_rate) == Fraction(1, 5)
    x = Fraction(1, 2)
    assert exact(clock.fixation_probability(x, genic=0)) == x
    assert clock.mean_absorption_time(0, genic=1).is_zero()
    assert clock.conditional_time_to_fixation(1, genic=0).is_zero()
    assert clock.conditional_time_to_loss(0, genic=0).is_zero()
    assert clock.neutral_time_to_fixation(x) == clock.neutral_time_to_loss(x)
    neutral = clock.sde("x", "t", popgen.FrequencyDrift.neutral())
    assert neutral.drift[0].is_zero()
    assert (
        exact(
            clock.stationary_density(x, popgen.FrequencyDrift(0, Fraction(1, 20), Fraction(1, 20)))
        )
        == 1
    )
    with pytest.raises(ValueError):
        clock.neutral_time_to_fixation(0)
    with pytest.raises(ValueError):
        clock.neutral_time_to_loss(1)
    with pytest.raises(ValueError):
        popgen.FrequencyDiffusion.wright_fisher(0)


def test_coalescent_moments_and_unfolded_spectrum() -> None:
    moments = popgen.kingman_moments(3, 3)
    assert [exact(value) for value in moments.mrca] == [
        1,
        Fraction(4, 3),
        Fraction(26, 9),
        Fraction(80, 9),
    ]
    assert [exact(value) for value in moments.total_length] == [1, 3, 14, 90]
    assert exact(moments.covariance) == Fraction(7, 3)
    spectrum = popgen.NeutralSpectrum(4)
    assert [exact(value) for value in spectrum.expected_counts(theta=6)] == [6, 3, 2]
    assert [exact(value) for value in spectrum.fay_wu_h_weights()] == [Fraction(1, 3), 0, -1]
    assert tuple(map(exact, spectrum.neutrality_constants().watterson)) == (
        Fraction(11, 6),
        Fraction(49, 36),
    )
    with pytest.raises(ValueError):
        popgen.NeutralSpectrum(1)
    with pytest.raises(ValueError):
        spectrum.tajima_d([1, 2])
    with pytest.raises(ValueError):
        spectrum.normalized_fay_wu_h([0, 0, 0])


def test_demography_preserves_piecewise_epoch_boundaries() -> None:
    exponential = popgen.ExponentialDemography(6, 0)
    assert tuple(map(exact, exponential.hazards(4, 5))) == (1, 5)
    demography = popgen.PiecewiseDemography([popgen.Epoch(2, 3), popgen.Epoch(3, 6)], 12)
    rate, cumulative = demography.hazards(4, 5)
    assert [exact(value) for value, _, _, _ in rate.branches] == [2, 1]
    assert [predicate for _, predicate, _, _ in rate.branches] == ["negative", "negative"]
    assert exact(rate.default) == Fraction(1, 2)
    assert exact(cumulative.default) == 7
    with pytest.raises(ValueError):
        exponential.hazards(0, 1)
    with pytest.raises(ValueError):
        popgen.Epoch(0, 1)


def test_linkage_equilibrium_solves_native_linear_system() -> None:
    clock = popgen.FrequencyDiffusion.moran(10)
    model = popgen.OhtaKimuraMoments(clock, "1/10", "1/10", Fraction(1, 5))
    matrix, inhomogeneity = model.system()
    point = model.equilibrium()
    for i, offset in enumerate(inhomogeneity):
        assert (offset + sum(matrix[i, j] * value for j, value in enumerate(point))).is_zero()
    assert exact(model.stationary_ld_ratio() * point[2]) == exact(point[4])


def test_moment_closure_and_exact_integer_jumps() -> None:
    assert systems.powers_from_indices(2, [1, 0, 1]) == [1, 2]
    moments: dict[tuple[int, ...], int] = {(1,): 2, (2,): 5}
    assert exact(systems.moment_to_cumulant([2], moments.get)) == 1
    closure = systems.zero_high_cumulant([3], 2, moments.get)
    assert closure.retained_order == 2
    assert exact(closure.estimate) == 14
    process = systems.PolynomialJumpProcess(["x"], [([1], 2), ([-1], "x")])
    assert (
        exact(process.closed_moment_rhs([1], 1, lambda powers: 3 if powers == (1,) else None)) == -1
    )
    with pytest.raises(ValueError):
        systems.moment_to_cumulant([3], moments.get)
    with pytest.raises(ValueError):
        systems.powers_from_indices(2, [2])


def test_callback_errors_are_not_replaced_by_native_model_errors() -> None:
    error = RuntimeError("error from user callback")

    def missing_raw_moment(_powers: tuple[int, ...]) -> int:
        raise error

    def missing_loop_weight(_gap: int) -> int:
        raise error

    with pytest.raises(RuntimeError) as caught:
        systems.moment_to_cumulant([1], missing_raw_moment)
    assert caught.value is error
    with pytest.raises(RuntimeError) as caught:
        biophysics.poland_scheraga(3, 2, biophysics.PolandScheragaEnds.Free, missing_loop_weight)
    assert caught.value is error


def test_telegraph_exact_moments_and_variance_decomposition() -> None:
    process = systems.Telegraph(1, 1, lambda_=2, delta=1)
    assert exact(process.pgf(1).simplify()) == 1
    assert exact(process.raw_moment(1)) == 1
    assert exact(process.factorial_moment(2)) == Fraction(4, 3)
    assert exact(process.raw_moment(2)) == Fraction(7, 3)
    split = process.variance_split()
    assert exact(split.mean_conditional_variance) == 1
    assert exact(split.variance_conditional_mean) == Fraction(1, 3)
    assert exact(split.total()) == exact(process.fano_factor()) == Fraction(4, 3)
    with pytest.raises(ValueError):
        systems.Telegraph(0, 1, 2, 1)


def test_enzyme_tree_weights_and_flux_modes() -> None:
    transitions = [systems.Transition(0, 1, 2), systems.Transition(1, 0, 3)]
    enzyme = systems.KingAltman.derive(2, transitions, max_steps=20)
    assert [exact(value) for value in enzyme.tree_weights] == [3, 2]
    assert [exact(value) for value in enzyme.fractions()] == [Fraction(3, 5), Fraction(2, 5)]
    assert exact(enzyme.rate_law(total_enzyme=5, yields=[1, 0])) == 6
    with pytest.raises(ValueError):
        enzyme.rate_law(5, [1])
    stoichiometry = systems.Stoichiometry.from_matrix([[-1, 1]])
    assert stoichiometry.flux_kernel() == [[[E("1")], [E("1")]]]
    assert stoichiometry.conservation_kernel() == []
    directions = [systems.ReactionDirection.ForwardOnly] * 2
    modes = stoichiometry.elementary_flux_modes(directions, max_support_tests=4)
    assert [m.terms() for m in modes] == [[(0, Fraction(1)), (1, Fraction(1))]]
    with pytest.raises(ValueError):
        stoichiometry.elementary_flux_modes(directions[:1], 4)


def test_compartment_state_space_and_positive_fiber() -> None:
    assert systems.one_compartment(2, 6).dimensions == (1, 1, 1)
    assert systems.one_compartment_with_effect(2, 6, 3).dimensions == (2, 1, 2)
    metrics = systems.CentralImpulseMetrics.from_transfer("6/(s + 2)", "s")
    assert metrics.auc == Fraction(3)
    assert metrics.terminal_half_life == E("log(2)/2")
    fiber = systems.PositiveTwoCompartmentFiber.from_monic_coefficients([2, 8], [7, 10])
    assert fiber.forward_exchange_bounds() == (Fraction(1, 2), Fraction(3))
    realization = fiber.at(1)
    assert tuple(
        map(
            exact,
            (
                realization.central_loss,
                realization.peripheral_loss,
                realization.central_to_peripheral,
                realization.peripheral_to_central,
                realization.gain,
            ),
        )
    ) == (2, 2, 1, 2, 2)
    assert realization.realization().dimensions == (2, 1, 1)
    assert fiber.without_peripheral_loss().peripheral_loss.is_zero()
    with pytest.raises(ValueError):
        fiber.at(Fraction(1, 2))


def test_disease_free_linearization_and_exact_threshold() -> None:
    rates = epidemiology.SeirRates("b", 3, 2, 1)
    model = epidemiology.seir("r", "e", "i", rates)
    assert model.states == ["r", "e", "i"]
    linearization = model.disease_free([0])
    assert exact(linearization.infection_jacobian[0][1].subs({"b": 2})) == 2
    assert exact(linearization.transition_jacobian[1][0]) == -3
    assert exact(linearization.next_generation_matrix[0][0].subs({"b": 2})) == Fraction(1, 2)
    assert exact(linearization.next_generation_matrix[0][1].subs({"b": 2})) == Fraction(2, 3)
    assert exact(linearization.characteristic_polynomial("z").subs({"z": 1, "b": 2})) == Fraction(
        1, 2
    )
    root = linearization.reproduction_number_at({"b": 2})
    lo, hi = root.value.isolating_interval
    assert lo <= Fraction(1, 2) <= hi
    assert root.multiplicity == 1
    stability = linearization.equilibrium.strict_stability_region()
    assert stability.evaluate({"b": 2})
    assert not stability.evaluate({"b": 4})
    with pytest.raises(ValueError):
        model.disease_free([])
    with pytest.raises(ValueError, match="duplicate sample coordinate"):
        linearization.reproduction_number_at({"b": 2, E("b"): 2})


def test_compartmental_equilibrium_and_backward_certificate() -> None:
    sis = epidemiology.sis("i", 2, 1)
    assert sis.endemic([Fraction(1, 2)]).strict_stability_region().evaluate({})
    assert not sis.endemic([Fraction(3, 5)]).feasibility.evaluate({})
    assert sis.endemic_locus().evaluate({"i": Fraction(1, 2)})
    assert (
        not sis.with_nonnegative_constraints(["i - 3/4"])
        .endemic_locus()
        .evaluate({"i": Fraction(1, 2)})
    )
    assert (
        not epidemiology.sir("r", "i", 4, 1, 1).disease_free([0]).equilibrium.routh().is_hurwitz()
    )
    model = epidemiology.CompartmentalModel(["u"], ["i"], ["p - u + 2*i"], ["i*(u+i)"], ["i"])
    branch = model.backward_bifurcation(["p"], "p", 1, [2, 1], [0, 1])
    assert exact(branch.crossing) == 1
    assert exact(branch.curvature) == 3
    assert branch.region.evaluate({})
    with pytest.raises(ValueError):
        model.backward_bifurcation([1], "p", 1, [2, 1], [0, 1])


def test_ecological_fields_and_price_decomposition() -> None:
    model = epidemiology.LotkaVolterra(["x", "y"], [4, 5], [[-2, -1], [-1, -3]])
    equilibrium = model.interior_equilibrium()
    assert [exact(value) for value in equilibrium.point] == [Fraction(7, 5), Fraction(6, 5)]
    assert exact(equilibrium.jacobian[0][1]) == Fraction(-7, 5)
    assert equilibrium.routh().is_hurwitz()
    replicator = epidemiology.ReplicatorMutator(
        [Fraction(1, 3), Fraction(2, 3)],
        [3, 1],
        [[Fraction(3, 4), Fraction(1, 4)], [Fraction(1, 2), Fraction(1, 2)]],
    )
    assert [exact(value) for value in replicator.field] == [Fraction(19, 36), Fraction(-19, 36)]
    assert replicator.admissibility.evaluate({})
    price = epidemiology.PriceDecomposition([1, 2, 3], [2, 1, 3], [1, 2, 4], [2, 0, 5])
    assert tuple(map(exact, (price.change, price.between, price.within))) == (
        Fraction(73, 78),
        Fraction(31, 78),
        Fraction(7, 13),
    )
    assert exact(price.change - price.between - price.within) == 0
    derivatives = epidemiology.AdaptiveDerivatives("(m-r)*(3-2*r)-3*(m-r)^2", "r", "m")
    assert exact(derivatives.convergence_slope) == -2
    assert exact(derivatives.invasion_curvature) == -6
    region = derivatives.attracting_noninvasion_region()
    assert region.evaluate({"r": Fraction(3, 2)})
    assert not region.evaluate({"r": 1})


def test_helix_partitions_preserve_bound_site_moment_and_empty_chain() -> None:
    helix = biophysics.zimm_bragg(2, 2, 3)
    assert exact(helix.partition_sum) == 31
    assert exact(helix.weighted_bound_sites) == 48
    assert exact(helix.helicity()) == Fraction(24, 31)
    assert biophysics.zimm_bragg(0, 2, 3).helicity() is None
    ends = biophysics.PolandScheragaEnds.Bound
    bound = biophysics.poland_scheraga(3, 2, ends, lambda gap: Fraction(1, 2**gap))
    assert exact(bound.partition_sum) == 10
    assert exact(bound.weighted_bound_sites) == 28
    with pytest.raises(TypeError):
        biophysics.poland_scheraga(0, 2, ends, cast("Callable[[int], int]", object()))


def test_abstract_matching_counts_generating_function_and_dominant_root() -> None:
    assert [biophysics.noncrossing_perfect_matching_count(n) for n in range(6)] == [
        1,
        1,
        2,
        5,
        14,
        42,
    ]
    assert biophysics.noncrossing_matching_count(100, 0) > 2**128
    generating_function = biophysics.noncrossing_matching_ogf(0, "z")
    for n, count in enumerate([1, 1, 2, 4, 9]):
        assert biophysics.noncrossing_matching_count(n, 0) == count
        derivative = generating_function.diff("z", n) if n else generating_function
        assert exact(derivative.subs({"z": 0})) == count * factorial(n)
    law = biophysics.noncrossing_matching_asymptotic(0, "z")
    lo, hi = law.singularity.interval
    assert lo <= Fraction(1, 3) <= hi
    amplitude, variable = law.amplitude
    assert variable == E("z")
    assert not amplitude.is_zero()
    with pytest.raises(ValueError):
        biophysics.noncrossing_matching_asymptotic(2, "z", max_degree=2)


def test_maximum_noncrossing_matching_obeys_arc_constraints() -> None:
    edges = [(0, 2), (0, 5), (1, 4), (2, 3), (3, 5)]
    assert biophysics.maximum_noncrossing_matching(6, 0, edges) == 3
    assert biophysics.maximum_noncrossing_matching(6, 1, edges) == 2
    assert biophysics.maximum_noncrossing_matching(4, 0, [(0, 2), (1, 3)]) == 1
    assert biophysics.maximum_noncrossing_matching(0, 0, []) == 0
    with pytest.raises(ValueError):
        biophysics.maximum_noncrossing_matching(3, 0, [(0, 3)])


def test_polymer_piecewise_extension_and_exact_wlc_response() -> None:
    zero_load = biophysics.fjc_extension_fraction(0)
    assert zero_load.branches == []
    assert exact(zero_load.default) == 0
    [(value, op, left, right)] = biophysics.fjc_extension_fraction("f").branches
    assert value.is_zero() and op == "equal" and left == E("f") and exact(right) == 0
    assert exact(biophysics.fjc_linear_extension_approximation(-2)) == Fraction(-2, 3)
    assert exact(biophysics.fjc_mean_square_end_to_end(3, Fraction(5, 2))) == Fraction(75, 4)
    assert biophysics.wlc_mean_square_end_to_end(0, 3).simplify().is_zero()
    assert exact(biophysics.wlc_gaussian_force_approximation(Fraction(1, 10))) == Fraction(3, 20)
    assert exact(biophysics.wlc_marko_siggia_force_approximation(Fraction(1, 2))) == Fraction(5, 4)
    expansion = biophysics.thermodynamic_extension_series(5)
    assert expansion[:4] == [Fraction(0), Fraction(2, 3), Fraction(0), Fraction(-44, 135)]
    assert expansion[4] == 0
    with pytest.raises(ValueError):
        biophysics.wlc_linear_response_force_approximation(0, 1, 0)
    with pytest.raises(ValueError):
        biophysics.wlc_marko_siggia_force_approximation(1)


def test_passive_cable_resolvent_and_boundary_domain() -> None:
    cable = biophysics.PassiveCable(1, 0)
    resolvent = cable.whole_line_resolvent(0, 4)
    assert exact(simplify(resolvent, full=True).simplify()) == Fraction(1, 4)
    kernel = cable.whole_line_impulse(0, 1)
    assert kernel.simplify() == E("(4*Pi())^(-1/2)").simplify()
    clamped = cable.interval_resolvent(biophysics.CableBoundary.Clamped, 2, 0, 1, 1)
    assert simplify(clamped, full=True).is_zero()
    with pytest.raises(ValueError):
        cable.interval_resolvent(biophysics.CableBoundary.Sealed, 2, 1, 0, 1)
    with pytest.raises(ValueError):
        biophysics.PassiveCable(0, 1)


def test_planar_critical_manifold_and_hopf_coefficient() -> None:
    system = biophysics.fitzhugh_nagumo(["v", "w"], 0, 0, Fraction(1, 2), 2)
    assert system.states == ("v", "w")
    fast = system.fast_critical_manifold(biophysics.FastState.First)
    assert fast.residual == system.nullcline_residuals[0]
    assert [exact(fast.normal_eigenvalue.subs({"v": x})) for x in range(3)] == [1, 0, -3]
    mode = [[1, 0], [1, -1]]
    hopf = system.hopf_coefficient_at([0, 0], 1, mode)
    assert exact(hopf.coefficient) == Fraction(-1, 2)
    assert hopf.criticality == "supercritical"
    with pytest.raises(ValueError):
        system.hopf_coefficient_at([0, 0], 2, mode)
    with pytest.raises(ValueError):
        biophysics.PlanarSystem(["v", "v"], [0, 0])


def test_neural_parameter_objects_construct_exact_fields() -> None:
    membrane = biophysics.Membrane(2, 2, biophysics.Conductance(1, 0))
    lecar = biophysics.MorrisLecar(
        membrane, biophysics.Conductance(3, 5), biophysics.Conductance(4, -2), [1, 2], [1, 4], 3
    )
    hodgkin_huxley = biophysics.ReducedHodgkinHuxley(
        membrane,
        biophysics.Conductance(8, 3),
        biophysics.Conductance(16, 0),
        Fraction(1, 2),
        [1, 1],
        "v",
        1,
    )
    for system in (lecar.system(["v", "n"]), hodgkin_huxley.system(["v", "n"])):
        values = [
            exact(simplify(field.subs({"v": 1, "n": Fraction(1, 2)}), full=True))
            for field in system.nullcline_residuals
        ]
        assert values == [Fraction(1, 2), 0]
    population = biophysics.WilsonCowanPopulation(2, 1, 2, 1, Fraction(1, 3), 5, Fraction(2, 3))
    field = biophysics.wilson_cowan(["e", "i"], population, population)
    assert all(
        f.subs({"e": Fraction(1, 3), "i": Fraction(1, 3)}).simplify().is_zero()
        for f in field.nullcline_residuals
    )


def exact(expression: Expr | None) -> Fraction:
    assert expression is not None
    rational = expression.as_rational()
    assert rational is not None
    return Fraction(*rational)
