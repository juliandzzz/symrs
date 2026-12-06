"""Exact replay, provenance, and notebook contracts for spectral geometry."""

from __future__ import annotations

import json
from fractions import Fraction
from itertools import combinations, product
from types import MappingProxyType
from typing import Literal

import pytest
from symrs import E, RealBall, api, polynomial, verify
from symrs.numerics import evaluate_ball
from symrs.tcs import spectral_geom as sg

_QUAD = "d_0_1^2 + d_1_2^2 + d_2_3^2 + d_0_3^2 - d_0_2^2 - d_1_3^2"
_PENTAGON = (
    "3*(d_0_1^2 + d_1_2^2 + d_2_3^2 + d_3_4^2 + d_0_4^2)"
    " - (d_0_2^2 + d_1_3^2 + d_2_4^2 + d_0_3^2 + d_1_4^2)"
)


def test_intrinsic_volume_of_segment_and_flat_square() -> None:
    assert sg.intrinsic_volume_1d([Fraction(1, 2), "3/2"]) == Fraction(1)
    square = [(0, 0), (1, 0), (1, 1), (0, 1)]
    planar, expression, hull = sg.intrinsic_volume_2d(square)
    assert planar == RealBall(2) and expression == E(2)
    assert hull == [0, 1, 2, 3]
    embedded, facets, edges = sg.intrinsic_volume_3d([(x, y, 0) for x, y in square])
    assert embedded == planar and (facets, edges) == (0, 0)


def test_intrinsic_volume_in_three_dimensions() -> None:
    cube, facets, edges = sg.intrinsic_volume_3d(list(product((0, 1), repeat=3)))
    assert 3 in cube and (facets, edges) == (6, 12)

    # The rational-coordinate tetrahedron has edge length sqrt(2).
    tetrahedron, facets, edges = sg.intrinsic_volume_3d(
        [(0, 0, 0), (1, 1, 0), (1, 0, 1), (0, 1, 1)]
    )
    unit_tetrahedron = tetrahedron / RealBall(2).sqrt()
    reference = evaluate_ball("3*acos(-1/3) / (4*atan(1))")
    assert (facets, edges) == (4, 6)
    assert abs(unit_tetrahedron - reference).upper < Fraction(1, 10**30)


def test_triangle_primal_certificates_and_rectangular_formula() -> None:
    tensor = sg.WeightedHypergraphTensor.triangle()
    assert tensor.weights == {(0, 1): Fraction(1), (0, 2): Fraction(1), (1, 2): Fraction(1)}
    line = sg.optimize_1d_exact(tensor)
    plane = sg.certify_euclidean_placement(tensor, 2, [[0, 0], [1, 0], [0, 1]])
    lifted = sg.search_euclidean_lower_bound(
        tensor, 2, limits=sg.SpectralGeomLimits(max_search_restarts=0)
    )
    spatial = sg.certify_euclidean_placement(tensor, 3, [[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    for certificate in (line, plane, lifted):
        assert certificate.exact_ratio == Fraction(2) and certificate.verify()
        assert certificate.certified_lower_bound() <= 2 <= certificate.certified_upper_bound()
    assert spatial.verify() and 2 in spatial.ratio_ball
    assert line.coordinates is not None and line.dimension == 1
    assert plane.exact_subset_exprs is not None and plane.exact_subset_exprs[(0, 1)] == E(1)
    assert "<polygon" in plane._repr_svg_() and "(1, 0)" in plane._repr_svg_()
    assert all(c._repr_svg_().startswith("<svg") for c in (line, spatial))

    tripod = sg.evaluate_calibrated_tripod(tensor)
    star = sg.evaluate_calibrated_star_tree(tensor, [1, 1, 1], Fraction(8, 3))
    explicit_star = sg.evaluate_calibrated_star_tree_with_subset_costs(
        tensor, [1, 1, 1], MappingProxyType({(0, 1, 2): "8/3"})
    )
    with pytest.raises(ValueError, match="duplicate calibrated subset"):
        sg.evaluate_calibrated_star_tree_with_subset_costs(
            tensor, [1, 1, 1], {(0, 1, 2): 2, (2, 1, 0): 3}
        )
    for certificate in (tripod, star, explicit_star):
        assert certificate.exact_ratio == Fraction(9, 4) and certificate.verify()
        assert certificate.distances is not None and certificate.distances[(0, 2)] == Fraction(2)
    assert json.loads(tripod.to_json())["exact_ratio"] == "9/4"
    assert "theorem tripod_witness" in tripod.export_lean4("tripod_witness")
    assert sg.rectangular_mm_exponent(1, 1, 1) == Fraction(9, 4)
    assert sg.rectangular_mm_exponent(1, 1, Fraction(1, 2)) == Fraction(2)


def test_linear_relaxation_and_farkas_certificate() -> None:
    target = sg.WeightedHypergraphTensor.triangle().to_linear_expr()
    base = sg.AxiomProfile.base_spectral()
    assert base.name == "BaseSpectral"
    not_implied = sg.prove_linear_bound_lp(target, 2, base)
    assert (
        not_implied.kind == "not_implied_by_linear_relaxation" and not_implied.certificate is None
    )
    assert not_implied.witness is not None and not_implied.witness.objective_value == Fraction(3)
    euclidean = sg.prove_linear_bound_lp(target, 2, sg.AxiomProfile.euclidean_triangle())
    assert euclidean.kind == "proved" and euclidean.witness is None
    farkas = euclidean.certificate
    assert farkas is not None and farkas.tight_lp_bound == Fraction(2) and farkas.verify()
    assert any(premise[0] == "euclidean_triangle_perimeter" for premise, _ in farkas.multipliers)
    payload = json.loads(farkas.to_json())
    assert payload["kind"] == "dual_lp" and payload["tight_lp_bound"] == "2"
    lean = farkas.export_lean4("euclidean_triangle_bound")
    assert lean.startswith("import Mathlib") and "theorem euclidean_triangle_bound" in lean
    assert "linarith only" in lean
    tripod = sg.prove_linear_bound_lp(
        target, Fraction(9, 4), sg.AxiomProfile.calibrated_tripod()
    ).certificate
    assert tripod is not None and tripod.tight_lp_bound == Fraction(9, 4) and tripod.verify()


def test_custom_profiles_and_explicit_linear_premises() -> None:
    chart = sg.AxiomProfile.euclidean_chart(2)
    assert chart.contains("euclidean_gram_psd_2d") and chart.has_nonlinear_axioms
    profile = sg.AxiomProfile.custom("custom", ["cat0_quad"]).with_name("<cat0>")
    profile = profile.with_axiom("cat0_ptolemy").without_axiom("cat0_quad")
    assert profile.tags == ["cat0_ptolemy"] and "&lt;cat0&gt;" in profile._repr_html_()
    with pytest.raises(ValueError, match="unknown spectral-geometry axiom"):
        profile.contains("CAT0Quad")

    target = sg.WeightedHypergraphTensor.triangle().to_linear_expr()
    premise = ("normalization", "additional_upper", target, Fraction(2), False)
    result = sg.prove_linear_bound_lp(
        target, 2, sg.AxiomProfile.base_spectral(), extra_constraints=[premise]
    )
    cert = result.certificate
    assert cert is not None and cert.verify() and cert.tight_lp_bound == Fraction(2)
    assert cert.extra_constraints[0][1] == "additional_upper"


def test_cat0_pentagon_sos_composes_with_independent_verification() -> None:
    cert = sg.prove_quadratic_cat0_inequality_sos(5, _PENTAGON, sg.AxiomProfile.cat0_metric())
    assert cert is not None and cert.verify()
    assert cert.method == "positivstellensatz_sos" and cert.backend is None
    assert cert.target_nonnegative.to_expr().expand() == E(_PENTAGON).expand()
    assert {tag for tag, _ in cert.used_axioms} == {"cat0_quad"}
    proof = cert.to_proof_certificate()
    assert isinstance(proof, verify.ProofCertificate)
    assert verify.verify_certificate(proof).kind == "positivstellensatz_sos"
    assert verify.export_lean4(proof).startswith("import Mathlib")
    assert "theorem cat0_pentagon" in cert.export_lean4("cat0_pentagon")
    assert json.loads(cert.to_json())["kind"] == "nonlinear_metric"


def test_metric_proof_and_non_cat0_counterexample() -> None:
    quad = E(_QUAD)
    proved = sg.prove_metric_inequality_smt(4, polynomial(quad), sg.AxiomProfile.cat0_metric())
    assert (
        proved.kind == "proved" and proved.certificate is not None and proved.certificate.verify()
    )
    fixed: list[tuple[str, str, Literal["=="]]] = [
        (f"fixed_{i}_{j}", f"d_{i}_{j} - {2 if (i, j) in {(0, 2), (1, 3)} else 1}", "==")
        for i, j in combinations(range(4), 2)
    ]
    disproved = sg.prove_metric_inequality_smt(
        4, quad, sg.AxiomProfile.base_spectral(), normalize_edge=(0, 1), extra_constraints=fixed
    )
    assert disproved.kind == "counterexample"
    model = disproved.counterexample
    assert model is not None and model.distances[(0, 2)] == "2" and model.target_value == "-4"
    assert (
        "MetricCounterexample" in model._repr_html_()
        and "counterexample" in disproved._repr_html_()
    )


@pytest.mark.parametrize("backend", ["nlsat", "cad"])
def test_metric_backend_selected_after_quadratic_prepass(backend: Literal["nlsat", "cad"]) -> None:
    result = sg.prove_metric_inequality_smt(
        2, "d_0_1 - 1", sg.AxiomProfile.base_spectral(), normalize_edge=(0, 1), backend=backend
    )
    cert = result.certificate
    assert cert is not None and cert.backend == backend and cert.verify()
    assert cert.normalize_edge == (0, 1) and cert.to_proof_certificate() is None


def test_cegar_reports_exact_cat0_deficits_on_lp_witness() -> None:
    diagonals = {(0, 2), (1, 3)}
    pairs = [(edge, 2 if edge in diagonals else -1) for edge in combinations(range(4), 2)]
    target = sg.LinearSpectralExpr(4, [*pairs, ((0, 1, 2, 3), 1)])
    result = sg.prove_linear_or_separate_cegar(target, 2, sg.AxiomProfile.cat0_metric())
    assert (
        result.kind == "separated" and result.metric_outcome is None and result.certificate is None
    )
    witness = result.witness
    assert witness is not None and witness.objective_value == Fraction(3)
    deficits = {tag: deficit for tag, _label, deficit in witness.violated_nonlinear_axioms}
    assert deficits == {"cat0_quad": Fraction(1), "cat0_ptolemy": Fraction(1, 2)}
    assert "CegarOutcome" in result._repr_html_() and "LpExtremalWitness" in witness._repr_html_()


def test_notebook_representations_and_offline_api_discovery() -> None:
    tensor = sg.WeightedHypergraphTensor.complete_uniform_hypergraph(3, 3)
    objective = tensor.to_linear_expr()
    profile = sg.AxiomProfile.cat0_metric()
    primal = sg.evaluate_calibrated_tripod(tensor)
    linear = sg.prove_linear_bound_lp(objective, 1, profile)
    metric = sg.prove_metric_inequality_smt(4, _QUAD, profile)
    assert linear.certificate is not None and metric.certificate is not None
    for obj in (
        sg.SpectralGeomLimits(),
        tensor,
        objective,
        profile,
        primal,
        linear,
        linear.certificate,
        metric,
        metric.certificate,
    ):
        assert "symrs-card" in obj._repr_html_()
    assert tensor._repr_latex_().startswith(r"$\Delta_")
    assert r"\otimes" in sg.WeightedHypergraphTensor.triangle()._repr_latex_()
    assert objective._repr_latex_() == r"$\delta_{0,1,2}$"
    assert "Hyperedge" in tensor._repr_svg_() and "Center" in primal._repr_svg_()
    names = {item.name for item in api.list_module("symrs.tcs.spectral_geom")}
    assert {
        "WeightedHypergraphTensor",
        "prove_metric_inequality_smt",
        "NonlinearMetricCertificate",
    } <= names
