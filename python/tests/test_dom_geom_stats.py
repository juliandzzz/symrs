"""Python boundary tests for tensor, geometry, probability, and SDE algorithms."""

from __future__ import annotations

from fractions import Fraction
from math import exp

import pytest
from symrs import E, diffgeom, sde, stats, tensor
from symrs.interop import parse_mathematica
from symrs.special import digamma, log_gamma


def test_signed_permutation_composes_on_the_left() -> None:
    left = tensor.SignedPermutation([1, 2, 0], -1)
    right = tensor.SignedPermutation([1, 0, 2])
    composed = left.compose(right)

    assert composed.images == [2, 1, 0]
    assert composed.sign == -1
    assert composed.compose(composed.inverse()) == tensor.SignedPermutation.identity(3)
    assert left.inverse().images == [2, 0, 1]
    assert left.inverse().sign == -1
    with pytest.raises(ValueError, match="degrees must match"):
        left.compose(tensor.SignedPermutation.identity(2))


def test_signed_group_membership_and_stabilizer_transversal() -> None:
    first = tensor.SignedPermutation([1, 0, 2], -1)
    second = tensor.SignedPermutation([0, 2, 1], -1)
    group = tensor.SignedPermutationGroup(3, [first, second])

    assert group.degree == 3
    assert group.order == 6
    assert group.base == [0, 1, 2]
    assert group.contains(first.compose(second))
    assert not group.contains(tensor.SignedPermutation([1, 0, 2]))
    assert not group.contains(tensor.SignedPermutation.identity(2))
    strong = tensor.SignedPermutationGroup(3, group.strong_generators)
    assert strong.order == group.order
    assert strong.contains(first) and strong.contains(second)

    transversal = group.transversal(1)
    assert transversal[0] == tensor.SignedPermutation.identity(3)
    assert all(perm.images[0] == 0 for perm in transversal)
    assert {perm.images[1] for perm in transversal} == {1, 2}
    assert group.transporter(1, 2) == second
    assert group.transporter(1, 0) is None
    assert group.transporter(3, 0) is None
    with pytest.raises(ValueError, match="level out of range"):
        group.transversal(3)


def test_signed_group_order_includes_the_sign_kernel() -> None:
    negative_identity = tensor.SignedPermutation([0, 1], -1)
    swap = tensor.SignedPermutation([1, 0])
    group = tensor.SignedPermutationGroup(2, [negative_identity, swap])

    assert group.order == 4
    assert group.contains(negative_identity.compose(swap))
    assert len(group.transversal(0)) == 2
    with pytest.raises(ValueError, match="degree"):
        tensor.SignedPermutationGroup(1, [swap])


def test_standard_young_tableaux_validate_the_partition() -> None:
    tableaux = tensor.YoungTableau.standard([2, 2])

    assert [tableau.rows for tableau in tableaux] == [[[0, 1], [2, 3]], [[0, 2], [1, 3]]]
    assert tableaux[1] == tensor.YoungTableau([[0, 2], [1, 3]])
    assert tableaux[1].rank == 4
    with pytest.raises(ValueError, match="partition"):
        tensor.YoungTableau.standard([1, 2])
    with pytest.raises(ValueError, match="tableau entries"):
        tensor.YoungTableau([[0, 1], [1]])


def test_young_projection_is_idempotent_and_annihilates_garnir_residuals() -> None:
    names = list("abcd")
    head = tensor.TensorHead("T", [tensor.Variance.Covariant] * 4)
    factor = tensor.TensorFactor(head, [tensor.Index.covariant(name) for name in names])
    source = tensor.TensorSum([(1, tensor.TensorProduct([factor]))])
    tableau = tensor.YoungTableau([[0, 2], [1, 3]])
    projector = tensor.YoungProjector(tableau, names)

    assert projector.tableau == tableau
    assert projector.slots == names
    assert (Fraction(1, 12), [0, 1, 2, 3]) in projector.terms
    projected = projector.project(source)
    assert len(projected.terms) == 16
    assert projector.project(projected).canonicalize() == projected.canonicalize()
    assert all(
        not relation.canonicalize().is_zero() for relation in projector.garnir_relations(source)
    )
    residuals = projector.garnir_relations(projected)
    assert len(residuals) == 2
    assert all(relation.canonicalize().is_zero() for relation in residuals)
    with pytest.raises(ValueError, match="cannot select free index"):
        tensor.YoungProjector(tableau, ["a", "b", "c", "missing"]).project(source)


def test_multivariate_normal_preserves_marginal_order_and_conditions() -> None:
    gaussian = stats.MultivariateNormal([1, 2, 3], [[5, 2, 1], [2, 3, 0], [1, 0, 2]])

    marginal = gaussian.marginal([2, 0])
    assert marginal.mean == [E(3), E(1)]
    assert marginal.covariance == [[E(2), E(1)], [E(1), E(5)]]
    conditional = gaussian.condition([2, 1], [7, 5])
    assert conditional.mean == [E(5)]
    assert conditional.covariance == [[E("19/6")]]
    with pytest.raises(ValueError):
        gaussian.marginal([0, 0])


def test_multivariate_normal_pushforward_density_and_entropy() -> None:
    gaussian = stats.MultivariateNormal([2, -1], [[2, 1], [1, 3]])

    pushed = gaussian.affine_pushforward([[1, 2]], [3])
    assert pushed.mean == [E(3)]
    assert pushed.covariance == [[E(18)]]
    density = pushed.log_pdf([9])
    entropy = pushed.entropy()
    assert density.without_conditions() == parse_mathematica("-(2+Log[18]+Log[2*Pi])/2")
    assert entropy.without_conditions() == parse_mathematica("(1+Log[18]+Log[2*Pi])/2")
    with pytest.raises(ValueError):
        gaussian.affine_pushforward([[1, 2], [1, 2]], [0, 0])


def test_multivariate_normal_kl_for_unit_covariance() -> None:
    standard = stats.MultivariateNormal([0], [[1]])
    shifted = stats.MultivariateNormal([1], [[1]])

    assert shifted.kl_divergence(standard) == E("1/2")
    assert standard.kl_divergence(standard) == E(0)


def test_dirichlet_count_update_and_exact_moments() -> None:
    prior = stats.Dirichlet([1, 2, 3])
    posterior = prior.observe_counts([2, 0, 4])

    assert prior.concentration == [E(1), E(2), E(3)]
    assert posterior.concentration == [E(3), E(2), E(7)]
    assert posterior.mean() == [E("1/4"), E("1/6"), E("7/12")]
    variances = posterior.variance()
    assert variances == [E("3/208"), E("5/468"), E("35/1872")]
    covariance = posterior.covariance()
    assert [covariance[i][i] for i in range(3)] == variances
    assert covariance[0][1] == covariance[1][0] == E("-1/312")
    expected_entropy = log_gamma(1) + log_gamma(2) - log_gamma(3) + digamma(3) - digamma(2)
    assert stats.Dirichlet([1, 2]).entropy() == expected_entropy
    with pytest.raises(ValueError):
        prior.observe_counts([1, 2])


def test_wishart_moments_and_normalizer() -> None:
    wishart = stats.Wishart(4, [[2, 1], [1, 3]])

    assert wishart.mean() == [[E(8), E(4)], [E(4), E(12)]]
    assert wishart.variance() == [[E(32), E(28)], [E(28), E(72)]]
    expected = parse_mathematica("4*Log[2]+2*Log[5]+Log[Pi]/2")
    expected += log_gamma(2) + log_gamma(Fraction(3, 2))
    assert wishart.log_normalizer().without_conditions() == expected.without_conditions()
    with pytest.raises(ValueError):
        stats.Wishart(1, [[1, 0], [0, 1]])


def test_wishart_matrix_output_preserves_conditions_on_implicit_zeros() -> None:
    mean = stats.Wishart(4, [["v", 0], [0, 1]]).mean()

    assert mean[0][1].conditions
    assert mean[0][1].without_conditions() == E(0)


def test_normal_inverse_wishart_observe_is_independent_of_batching() -> None:
    prior = stats.NormalInverseWishart([0, 0], 2, 3, [[1, 0], [0, 1]])
    batch = prior.observe([[1, 2], [3, 0]])
    online = prior.observe([[1, 2]]).observe([[3, 0]])

    assert batch.location == online.location == [E(1), E("1/2")]
    assert batch.kappa == online.kappa == E(4)
    assert batch.degrees_of_freedom == online.degrees_of_freedom == E(5)
    assert batch.scale == online.scale == [[E(7), E(0)], [E(0), E(4)]]
    with pytest.raises(ValueError):
        prior.observe([[1, 2, 3]])


def test_factor_graph_eliminates_normalizes_and_preserves_query_order() -> None:
    unary = stats.Factor([(0, 2)], [3, 1])
    pair = stats.Factor([(0, 2), (1, 2)], [2, 1, 1, 4])
    graph = stats.FactorGraph([unary, pair])

    assert unary.scope == [(0, 2)]
    assert unary.values == [E(3), E(1)]
    conditional, weight = graph.eliminate([0], [(1, 1)], [])
    assert conditional.scope == [(0, 2)]
    assert conditional.values == [E("3/7"), E("4/7")]
    assert weight == E(7)
    marginal, weight = graph.eliminate([0], [], [1])
    assert marginal.values == [E("9/14"), E("5/14")]
    assert weight == E(14)
    joint, weight = graph.eliminate([1, 0], [], [])
    assert joint.scope == [(1, 2), (0, 2)]
    assert joint.values == [E("3/7"), E("1/14"), E("3/14"), E("2/7")]
    assert weight == E(14)
    with pytest.raises(ValueError):
        graph.eliminate([0], [], [])
    with pytest.raises(ValueError):
        graph.eliminate([0], [(1, 2)], [])


def test_null_tetrad_computes_exact_flat_weyl_scalars() -> None:
    metric = diffgeom.MetricTensor.minkowski(4)
    half = Fraction(1, 2)
    ell = [1, 1, 0, 0]
    n = [half, -half, 0, 0]
    m = [(0, 0), (0, 0), (half, half), (-half, half)]
    m_bar = [(re, -im) for re, im in m]
    tetrad = diffgeom.NullTetrad(metric, ell, n, m, m_bar)

    scalars = tetrad.weyl_scalars(metric.curvature())
    zero = (E(0), E(0))
    assert scalars.components == (zero,) * 5
    assert scalars.invariants() == (zero, zero)
    assert scalars.petrov_type() == diffgeom.PetrovType.O
    with pytest.raises(ValueError, match="complex conjugate"):
        diffgeom.NullTetrad(metric, ell, n, m, m)
    with pytest.raises(ValueError):
        diffgeom.NullTetrad(metric, ell[:3], n, m, m_bar)
    with pytest.raises(ValueError, match="metric certified by this tetrad"):
        tetrad.weyl_scalars(diffgeom.MetricTensor.minkowski(3).curvature())


@pytest.mark.parametrize(
    ("components", "expected"),
    [
        ([0, 0, 0, 0, 0], diffgeom.PetrovType.O),
        ([0, 0, 0, 0, 1], diffgeom.PetrovType.N),
        ([0, 0, 0, 1, 0], diffgeom.PetrovType.III),
        ([0, 0, 1, 0, 0], diffgeom.PetrovType.D),
        ([0, 0, 1, 0, 1], diffgeom.PetrovType.II),
        ([1, 0, 0, 0, 1], diffgeom.PetrovType.I),
    ],
)
def test_weyl_scalars_classify_all_petrov_types(
    components: list[int], expected: diffgeom.PetrovType
) -> None:
    scalars = diffgeom.WeylScalars((component, 0) for component in components)
    assert scalars.petrov_type() == expected


def test_weyl_scalars_retain_the_imaginary_component() -> None:
    scalars = diffgeom.WeylScalars([(0, 0), (0, 0), (0, 1), (0, 0), (0, 0)])

    assert scalars.components[2] == (E(0), E(1))
    assert scalars.invariants() == ((E(-3), E(0)), (E(0), E(1)))
    assert scalars.petrov_type() == diffgeom.PetrovType.D
    with pytest.raises(ValueError):
        diffgeom.WeylScalars([(0, 0)] * 4)


def test_killing_and_conformal_killing_distinguish_flat_symmetries() -> None:
    metric = diffgeom.MetricTensor.minkowski(2)
    translation = diffgeom.CoordinateTensor.vector(metric.chart, [1, 0])
    dilation = diffgeom.CoordinateTensor.vector(metric.chart, ["t", "x"])
    shear = diffgeom.CoordinateTensor.vector(metric.chart, ["x", 0])

    assert diffgeom.killing_equations(metric, translation).is_zero()
    assert diffgeom.is_killing_vector(metric, translation)
    assert diffgeom.is_conformal_killing_vector(metric, translation) == E(0)
    assert not diffgeom.is_killing_vector(metric, dilation)
    assert diffgeom.is_conformal_killing_vector(metric, dilation) == E(1)
    assert diffgeom.killing_equations(metric, shear).component((0, 1)) == E(-1)
    assert diffgeom.is_conformal_killing_vector(metric, shear) is None
    with pytest.raises(ValueError, match="vector field is Killing"):
        diffgeom.killing_conserved_quantity(metric, shear, "s", ["s", "s"])


def test_geodesic_residuals_and_killing_quantity_along_parametric_curve() -> None:
    chart = diffgeom.Chart(["t", "x"])
    metric = diffgeom.MetricTensor(chart, [[2, 1], [1, 1]])
    connection = diffgeom.Connection(metric)
    translation = diffgeom.CoordinateTensor.vector(chart, [1, 0])
    curve = ["s**2", "s**3"]

    assert diffgeom.geodesic_equations(connection, E("s"), curve) == [E(2), E("6*s")]
    quantity = diffgeom.killing_conserved_quantity(metric, translation, "s", curve)
    assert (quantity - E("4*s+3*s**2")).simplify() == E(0)
    with pytest.raises(ValueError):
        diffgeom.geodesic_equations(connection, "s", curve[:1])


def test_adm_nonleading_time_coordinate_and_nonconstant_shift() -> None:
    chart = diffgeom.Chart(["x", "t", "y"])
    metric = diffgeom.MetricTensor(chart, [[1, "x*y", 0], ["x*y", "(x*y)**2-1", 0], [0, 0, 1]])
    adm = diffgeom.AdmDecomposition(metric, 1)

    assert adm.lapse == E(1)
    assert adm.spatial_metric.chart.coordinates == [E("x"), E("y")]
    assert adm.spatial_metric.signature() == (2, 0)
    assert adm.shift.variance == (1, 0)
    assert adm.shift.component((0,)) == E("x*y")
    curvature = adm.extrinsic_curvature
    assert curvature.variance == (0, 2)
    assert curvature.component((0, 0)) == E("y")
    assert curvature.component((0, 1)) == E("x/2")
    assert adm.hamiltonian_constraint() == E("-x**2/2")
    momentum = adm.momentum_constraint()
    assert momentum.variance == (0, 1)
    assert momentum.component((0,)) == E(0)
    assert momentum.component((1,)) == E("-1/2")
    with pytest.raises(IndexError):
        diffgeom.AdmDecomposition(metric, 3)


def test_linear_f_r_matches_einstein_hilbert_with_cosmological_constant() -> None:
    metric = diffgeom.MetricTensor.minkowski(2)
    hilbert = diffgeom.einstein_hilbert(metric, lambda_=2)
    modified = diffgeom.f_r(metric, "R-4", "R")

    for equations in (hilbert, modified):
        assert equations.variance == (0, 2)
        assert equations.component((0, 0)) == E(-2)
        assert equations.component((1, 1)) == E(2)
        assert diffgeom.covariant_divergence(metric, equations).is_zero()
    with pytest.raises(ValueError):
        diffgeom.einstein_hilbert(metric, lambda_="t")


def test_brans_dicke_noether_residual_vanishes_off_shell() -> None:
    metric = diffgeom.MetricTensor(diffgeom.Chart(["x", "y"]), [[1, 0], [0, 1]])
    equations = diffgeom.brans_dicke(metric, "x", 0, "Phi**2", "Phi")
    point = {"x": 2.0, "y": 0.0}

    assert isinstance(equations, diffgeom.BransDickeEquations)
    assert equations.metric_lhs.component((0, 0)).eval_f64(point) == pytest.approx(2)
    assert equations.scalar_lhs.eval_f64(point) == pytest.approx(-4)
    divergence = equations.metric_divergence()
    assert divergence.component((0,)).eval_f64(point) == pytest.approx(2)
    assert divergence.component((1,)).eval_f64(point) == pytest.approx(0)
    assert equations.noether_residual().is_zero()


def test_covariant_divergence_contracts_the_first_slot_in_a_null_basis() -> None:
    chart = diffgeom.Chart(["x", "y"])
    metric = diffgeom.MetricTensor(chart, [[0, 1], [1, 0]])
    tensor_field = diffgeom.CoordinateTensor(chart, 0, 2, [0, "y**2", "x**3", 0])

    divergence = diffgeom.covariant_divergence(metric, tensor_field)
    assert divergence.variance == (0, 1)
    assert divergence.component((0,)) == E("3*x**2")
    assert divergence.component((1,)) == E("2*y")
    with pytest.raises(ValueError):
        diffgeom.covariant_divergence(metric, divergence)


def test_malliavin_variation_differentiates_the_ito_drift() -> None:
    system = sde.SdeSystem(
        ["x", "y"], "t", ["x*y", 0], [["x", 0, 2], ["y", "x", 0]], convention="stratonovich"
    )
    variation = sde.malliavin_variation(system)

    assert isinstance(variation, sde.MalliavinVariation)
    assert variation.jump == [[E("x"), E(0), E(2)], [E("y"), E("x"), E(0)]]
    assert variation.drift_jacobian == [[E("y+1/2"), E("x")], [E(0), E("1/2")]]
    assert variation.diffusion_jacobians == [
        [[E(1), E(0)], [E(0), E(1)]],
        [[E(0), E(0)], [E(1), E(0)]],
        [[E(0), E(0)], [E(0), E(0)]],
    ]


def test_scalar_affine_malliavin_derivative_preserves_time_branches() -> None:
    system = sde.SdeSystem.scalar("x", "t", "kappa*(mean-x)", "sigma")
    variation = sde.malliavin_variation(system)

    unresolved = variation.scalar_affine_derivative("dt", "dw", 3, 4)
    assert isinstance(unresolved, stats.PiecewiseValue)
    assert unresolved.branches == [
        (E("sigma*exp(-kappa*dt)"), "positive", E("dt"), None),
        (E("sigma"), "nonnegative", E("dt"), None),
    ]
    assert unresolved.default == E(0)
    before_noise = variation.scalar_affine_derivative(-1, "dw", 3, 4)
    assert before_noise is not None
    assert before_noise.branches == []
    assert before_noise.default == E(0)
    nonlinear = sde.malliavin_variation(sde.SdeSystem.scalar("x", "t", "x**2", "sigma"))
    assert nonlinear.scalar_affine_derivative("dt", "dw", 3, 4) is None


def test_bel_delta_uses_full_row_rank_diffusion_and_gbm_vega_is_exact() -> None:
    system = sde.SdeSystem(["x", "y"], "t", ["y", 0], [[2, 0, 2], [0, 2, 0]])
    delta = sde.bel_delta_weight(system, [[1, 1], [0, 1]], [3, -1], 2)

    assert isinstance(delta, sde.BelDeltaWeight)
    assert delta.integrand == [[E("1/4")], [E("-1/4")], [E("1/4")]]
    degenerate = sde.SdeSystem.scalar("x", "t", 0, 0)
    with pytest.raises(ValueError, match="full row rank"):
        sde.bel_delta_weight(degenerate, [[1]], [1], 1)
    assert sde.gbm_vega_weight(Fraction(1, 2), 4, 0) == E(-2)
    with pytest.raises(ValueError):
        sde.gbm_vega_weight(0, 4, 0)


def test_bel_delta_keeps_the_symbolic_horizon_domain() -> None:
    unit_diffusion = sde.SdeSystem.scalar("x", "t", 0, 1)
    integrand = sde.bel_delta_weight(unit_diffusion, [[1]], [1], "T").integrand[0][0]

    assert integrand.conditions
    assert integrand.without_conditions() == E("1/T").without_conditions()


@pytest.mark.parametrize(
    ("scheme", "expected"),
    [
        (sde.SdeScheme.EulerMaruyama, 12),
        (sde.SdeScheme.Milstein, 24),
        (sde.SdeScheme.WeakTaylor2, 33),
    ],
)
def test_symbolic_ito_steps_include_the_scheme_corrections(
    scheme: sde.SdeScheme, expected: int
) -> None:
    system = sde.SdeSystem.scalar("x", "t", "x", "2*x")
    step = sde.SymbolicStep(system, scheme, "dt", ["dw"])

    assert step.expressions[0].subs({"x": 2, "dt": 1, "dw": 2}).as_rational() == expected


def test_symbolic_heun_converts_the_ito_drift_and_validates_noise() -> None:
    system = sde.SdeSystem.scalar("x", "t", "t", "x")
    scheme = sde.SdeScheme.StratonovichHeun
    step = sde.SymbolicStep(system, scheme, "dt", ["dw"])

    assert step.expressions[0].subs({"x": 2, "t": 1, "dt": 1, "dw": 1}).as_rational() == 5
    with pytest.raises(ValueError):
        sde.SymbolicStep(system, scheme, "dt", [])


def test_feynman_kac_run_discount_and_terminal_weight_and_emits_both_targets() -> None:
    system = sde.SdeSystem(["x"], "t", ["c"], [[]])
    step = sde.SymbolicStep(system, sde.SdeScheme.EulerMaruyama, "dt", [])
    weight = sde.TerminalWeight("x0+2*tau", ["x0"], "tau", [])
    weighted = sde.FeynmanKacKernel(
        step, ["c"], "x", sde.TerminalPayoff.positive_part("x-1"), weight=weight
    )
    indicator = sde.FeynmanKacKernel(step, ["c"], "x", sde.TerminalPayoff.indicator_positive("x-1"))
    signed = sde.FeynmanKacKernel(step, ["c"], "x", sde.TerminalPayoff.expression("x-3"))
    expected = exp(-1.5)

    price, weighted_price = weighted.run([1], [1], (2, 3), 4, 10, 0)
    assert price == pytest.approx(expected)
    assert weighted_price == pytest.approx(3 * expected)
    assert weighted.run([1], [1], (2, 3), 4, 10, 0) == (price, weighted_price)
    price, weighted_price = indicator.run([1], [1], (2, 3), 4, 10, 0)
    assert price == pytest.approx(expected)
    assert weighted_price is None
    price, _ = signed.run([1], [1], (2, 3), 4, 10, 0)
    assert price == pytest.approx(-expected)

    rust = weighted.emit_rust()
    c99 = weighted.emit_c99()
    assert "pub fn symrs_feynman_kac(" in rust and "fn sde_weight(" in rust
    assert "int symrs_feynman_kac(" in c99 and "double sde_weight(" in c99
    assert "fn sde_weight(" not in indicator.emit_rust()
    with pytest.raises(ValueError):
        weighted.run([1], [1], (3, 2), 4, 10, 0)
    with pytest.raises(ValueError):
        weighted.run([1], [1], (2, 3), 4, 0, 0)


def test_feynman_kac_weight_receives_the_total_brownian_increment() -> None:
    system = sde.SdeSystem.scalar("x", "t", 0, 1)
    step = sde.SymbolicStep(system, sde.SdeScheme.EulerMaruyama, "dt", ["dw"])
    weight = sde.TerminalWeight("x-x0-w", ["x0"], "tau", ["w"])
    kernel = sde.FeynmanKacKernel(step, [], 0, sde.TerminalPayoff.expression(1), weight=weight)

    price, weighted_price = kernel.run([1], [], (0, 1), 8, 64, 42)
    assert price == 1
    assert weighted_price == pytest.approx(0, abs=1e-12)
    assert kernel.run([1], [], (0, 1), 8, 64, 42) == (price, weighted_price)
