"""Notebook representations preserve the meaning and structure of native results."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from fractions import Fraction
from math import dist
from xml.etree import ElementTree as ET

import pytest
import symrs as sr
from symrs import circuits, control, crnt, dsp, mechanics, quantum, sde, sparse_ad, stats, verify
from symrs.amo_optics import optics
from symrs.bio import phylogenetics, systems
from symrs.clifford import MetricSignature, Multivector
from symrs.condmat import topology
from symrs.continuum import integrable_pde
from symrs.crypto import PrimeCurve
from symrs.diffgeom import Chart, MetricTensor
from symrs.gravity import bhpt
from symrs.lie import SimpleLieAlgebra
from symrs.logic import automata, qe, sequent
from symrs.ml import causal
from symrs.numerics import NumericalIntegrator
from symrs.pde import fd_stencil, solve_characteristics
from symrs.qft import lattice
from symrs.statmech import noneq
from symrs.string import amplitudes
from symrs.tcs import spectral_graph
from symrs.tensor import Index, TensorFactor, TensorHead, Variance

_SVG = {"s": "http://www.w3.org/2000/svg"}


def test_expression_latex_renders_functions_rationals_and_escaped_symbols() -> None:
    theta = sr.Symbol("theta")
    assert _latex(sr.sin(theta)._repr_latex_()) == r"\sin\left(\theta\right)"
    assert _latex(sr.rational(-3, 5)._repr_latex_()) == r"-\frac{3}{5}"

    name = sr.Symbol(r"rate_1%${}\cmd")
    assert _latex(name._repr_latex_()) == r"rate\_1\%\$\{\}\text{\textbackslash}cmd"


def test_matrix_latex_preserves_entries_and_row_boundaries() -> None:
    matrix = sr.Matrix([[1, sr.Symbol("theta")], [0, Fraction(2, 3)]])

    body = _latex(matrix._repr_latex_())

    assert body.startswith(r"\begin{bmatrix}") and body.endswith(r"\end{bmatrix}")
    assert r"1 & \theta \\ 0 & \frac{2}{3}" in body


def test_symbolic_diagonal_matrix_latex_renders_implicit_zeros() -> None:
    matrix = sr.Matrix.diag(sr.Symbol("theta"), 2)

    body = _latex(matrix._repr_latex_())

    assert body.startswith(r"\begin{bmatrix}")
    assert r"\theta & 0 \\ 0 & 2" in body


def test_algebraic_root_latex_includes_polynomial_and_root_index() -> None:
    first = sr.AlgebraicRoot([-2, 0, 1], 0)
    second = sr.AlgebraicRoot([-2, 0, 1], 1)

    first_body = _latex(first._repr_latex_())
    second_body = _latex(second._repr_latex_())

    assert r"\operatorname{Root}" in first_body and "t^{2}" in first_body
    assert r"\operatorname{Root}" in second_body and "t^{2}" in second_body
    assert first_body.endswith(r", 0\right)")
    assert second_body.endswith(r", 1\right)")


def test_calculus_report_displays_the_exact_primitive() -> None:
    x = sr.Symbol("x")
    result = sr.risch(x**2, x, special=True)
    report = _html(result._repr_html_())

    assert report.findtext(".//section/div") == "elementary"
    assert result.antiderivative is not None
    assert sr.diff(result.antiderivative, x) == x**2
    assert _card_rows(report) == {"Antiderivative": str(result.antiderivative)}
    assert "x^{3}" in _latex(result.antiderivative._repr_latex_())


def test_calculus_reports_distinguish_unsupported_from_proved_non_elementary() -> None:
    x = sr.Symbol("x")
    unsupported = sr.risch(sr.E("f(x)"), x, special=True)
    proved = sr.risch(sr.exp(-(x**2)), x)

    report = _html(unsupported._repr_html_())
    assert report.findtext(".//section/div") == "unsupported"
    assert unsupported.unsupported_reason
    assert _card_rows(report) == {"Reason": unsupported.unsupported_reason}

    proof = proved.certificate
    assert proof is not None and proof.verify()
    report = _html(proved._repr_html_())
    assert report.findtext(".//section/div") == "non_elementary"
    assert _card_rows(report) == {"Obstruction": proof.reason}
    assert _card_rows(_html(proof._repr_html_())) == {
        "Variable": "x",
        "Tower generator": proof.generator,
    }


def test_compiled_expression_html_distinguishes_optimized_backend() -> None:
    compiled = sr.E("sin(x) + y^2 - x*y").compile(["x", "y"])

    report = _html(compiled._repr_html_())

    rows = _card_rows(report)
    assert int(rows["Instructions"]) > 0
    assert "CSE" in rows["Optimizer"] and "Horner" in rows["Optimizer"]


def test_vegas_result_html_reports_estimate_uncertainty_and_chi_squared() -> None:
    result = (
        NumericalIntegrator.continuous(1)
        .with_seed(11)
        .integrate(lambda sample: 3.0 * sample.c[0] ** 2, n_iter=3, n_samples=256, damping=0.5)
    )

    rows = _card_rows(_html(result._repr_html_()))

    estimate, error = rows["Estimate ± standard error"].split(" ± ")
    assert (float(estimate), float(error)) == (result.avg, result.err)
    assert float(error) > 0.0
    assert float(rows["χ²/dof (0 if undefined)"]) == result.chi_sq_per_dof
    assert int(rows["Evaluations"]) == result.evaluations == 3 * 256


def test_tensor_latex_keeps_covariant_and_contravariant_slots() -> None:
    head = TensorHead("T", [Variance.Contravariant, Variance.Covariant])
    tensor = TensorFactor(head, [Index.contravariant("i"), Index.covariant("j")])

    body = _latex(tensor._repr_latex_())

    assert body.startswith("T")
    assert "^{i}" in body and "_{j}" in body


def test_metric_latex_keeps_exact_entries_and_line_element() -> None:
    metric = MetricTensor(Chart(["t", "x"]), [[Fraction(-2, 3), 0], [0, 4]])

    body = _latex(metric._repr_latex_())

    assert r"\begin{bmatrix}" in body
    assert r"-\frac{2}{3}" in body and "4" in body
    assert all(rf"\mathrm{{d}}{v}^2" in body for v in "stx")


def test_lie_algebra_latex_preserves_cartan_type_and_rank() -> None:
    body = _latex(SimpleLieAlgebra.A(2)._repr_latex_())

    assert "A_{2}" in body


def test_clifford_latex_displays_signed_basis_blade() -> None:
    signature = MetricSignature.euclidean(3)
    bivector = Multivector(signature, [(3, Fraction(-2, 3))])

    body = _latex(bivector._repr_latex_())

    assert r"-\frac{2}{3}" in body
    assert body.index("e_{0}") < body.index("e_{1}")
    assert "e_{2}" not in body


def test_solver_periodic_set_latex_keeps_integer_parameterization() -> None:
    x = sr.Symbol("x")
    solutions = sr.solveset(sr.Eq(sr.sin(x), 0), x)

    body = _latex(solutions._repr_latex_())

    assert r"\pi" in body
    assert r"\in \mathbb{Z}" in body


def test_solver_kovacic_html_displays_certified_liouvillian_case() -> None:
    result = sr.ode.kovacic("2", 0, "x")

    report = _html(result._repr_html_())

    assert report.findtext(".//section/strong") == "Kovacic classification"
    assert report.findtext(".//section/div") == "Liouvillian"
    assert _card_rows(report)["Case"] == "1"


def test_ode_solution_latex_contains_the_actual_solution() -> None:
    solution = sr.dsolve(
        sr.Symbol("x"), 1, 0, -2, point=0, value=3, derivative=1
    )

    body = _latex(solution._repr_latex_())

    assert solution.expr.to_latex() in body
    assert r"\sqrt{2}" in body and "x" in body


def test_pde_characteristics_latex_identifies_the_implicit_relation() -> None:
    solution = solve_characteristics(("u", 1, 0), "x^2 + 1")

    body = _latex(solution._repr_latex_())

    assert solution.expression.to_latex() in body
    assert "implicit" in body.lower()


def test_distribution_html_names_the_family_and_preserves_exact_parameters() -> None:
    normal = stats.Distribution.normal(Fraction(3, 7), 2)

    report = _html(normal._repr_html_())

    assert "Normal" in "".join(report.itertext())
    rows = _card_rows(report)
    assert rows["Mean"] == "3/7"
    assert rows["Variance"] == "2"


def test_piecewise_latex_preserves_branch_order_and_otherwise_value() -> None:
    density = stats.Distribution.uniform(0, 1).transformed_pdf("y", "y/2", lower=0, upper=2)
    assert isinstance(density, stats.PiecewiseValue)

    body = _latex(density._repr_latex_())

    assert body.startswith(r"\begin{cases}") and body.endswith(r"\end{cases}")
    first, second, default = body.split(r" \\ ")
    assert r"\text{if }" in first and r"\le 0" in first
    assert r"\text{if }" in second and r"\ge 0" in second
    assert default == r"\frac{1}{2} & \text{otherwise} \end{cases}"


@pytest.mark.parametrize("convention", ["ito", "stratonovich"])
def test_sde_latex_distinguishes_stochastic_integral_conventions(convention: str) -> None:
    system = sde.SdeSystem.scalar("X", "t", "2*X", "3*X", convention=convention)

    body = _latex(system._repr_latex_())

    drift, diffusion = (sr.E(f"{scale}*X").to_latex() for scale in (2, 3))
    assert r"\mathrm{d}X &=" in body
    assert rf"\left({drift}\right)\,\mathrm{{d}}t" in body
    noise = r"\mathrm{d}W_{1}"
    if convention == "stratonovich":
        noise = r"\circ " + noise
    assert rf"\left({diffusion}\right)\,{noise}" in body


def test_sparse_jacobian_svg_places_only_the_nonzero_cells() -> None:
    jacobian = sparse_ad.sparse_jacobian(["x*y", "y*z"], ["x", "y", "z"])

    svg = _svg(jacobian._repr_svg_())

    assert "2 \N{MULTIPLICATION SIGN} 3" in _svg_labels(svg)
    assert {node.text for node in svg.findall("s:rect/s:title", _SVG)} == {
        "(0, 0)",
        "(0, 1)",
        "(1, 1)",
        "(1, 2)",
    }


def test_large_sparsity_svg_bins_the_full_shape_and_keeps_counts() -> None:
    pattern = sparse_ad.SparsityPattern(1, 65, [0, 3], [0, 1, 64])

    svg = _svg(pattern._repr_svg_())

    assert _svg_labels(svg) == [
        "1 \N{MULTIPLICATION SIGN} 65 · bins up to 1 \N{MULTIPLICATION SIGN} 2"
    ]
    assert [node.text for node in svg.findall("s:rect/s:title", _SVG)] == [
        "rows 0\N{EN DASH}0, columns 0\N{EN DASH}1: 2 stored",
        "rows 0\N{EN DASH}0, columns 64\N{EN DASH}64: 1 stored",
    ]
    assert _card_rows(_html(pattern._repr_html_()))["Stored entries"] == "3"


def test_presburger_latex_displays_quantifier_and_exact_relation() -> None:
    formula, term = qe.PresburgerFormula, qe.LinearTerm
    judgment = formula.exists("k", formula.eq(term.variable("k"), term(5)))

    body = _latex(judgment._repr_latex_())

    assert r"\exists" in body and "k" in body
    assert "=" in body and "5" in body


def test_proof_html_preserves_nested_inferences_and_escapes_atom_names() -> None:
    label = "p<em>&\"'"
    p = sequent.Formula.atom(label)
    goal = sequent.Sequent.goal(sequent.Formula.imp(p, p))
    proof = sequent.prove(goal, sequent.SequentLogic.Classical)
    assert proof is not None

    report = _html(proof._repr_html_())

    inference = "div[@class='symrs-inference']"
    root = report.find(inference)
    assert root is not None
    assert root.find(f".//{inference}") is not None
    assert {node.text for node in root.findall(".//small")} >= {"Id", "→R"}
    assert "⊢" in "".join(root.itertext())
    assert label in "".join(root.itertext())
    assert not root.findall(".//em")


def test_dfa_svg_marks_start_accepting_states_and_literal_transitions() -> None:
    dfa = automata.Regex.literal("a").to_dfa()

    svg = _svg(dfa._repr_svg_())

    assert svg.findtext("s:title", namespaces=_SVG) == "DFA"
    assert {"q0 (start)", "a"} <= set(_svg_labels(svg))
    assert len(svg.findall("s:g/s:title", _SVG)) == 3
    assert len(svg.findall("s:circle", _SVG)) == 4  # One accepting state is double-ringed.
    assert len(svg.findall("s:path", _SVG)) == 4  # Labels sharing a successor share an edge.


def test_smt_latex_preserves_logical_operations_and_exact_bounds() -> None:
    formula = verify.SmtFormula.compare("x", "<=", Fraction(1, 2))
    formula &= verify.SmtFormula.proposition("enabled")

    body = _latex(formula._repr_latex_())

    assert r"\land" in body and r"\leq" in body
    assert r"\frac{1}{2}" in body and "enabled" in body


def test_smt_sat_html_includes_model_witness_table() -> None:
    formula = verify.SmtFormula.compare("x^2", "==", 2)
    formula &= verify.SmtFormula.compare("x", ">", 0)
    result = verify.smt_solve(formula)

    report = _html(result._repr_html_())

    assert report.findtext(".//section/strong") == "SmtResult"
    assert _card_rows(report)["Status"] == "sat"
    table = report.find(".//details/table")
    assert table is not None
    assert _column_headers(table) == ["Variable", "Sort", "Value"]
    [row] = [[cell.text for cell in row] for row in table.findall("tbody/tr")]
    assert row[:2] == ["x", "Real"]
    assert row[2] is not None and r"\operatorname{RootOf}" in row[2]


def test_tcs_weighted_graph_svg_preserves_an_exact_edge_weight() -> None:
    graph = spectral_graph.WeightedGraph(3, [(0, 2, Fraction(2, 3))])

    svg = _svg(graph._repr_svg_())

    assert {"0", "1", "2", "2/3"} <= set(_svg_labels(svg))
    assert len(svg.findall("s:path", _SVG)) == 1
    assert not svg.findall("s:polygon", _SVG)  # This is an undirected edge.


def test_crypto_curve_latex_displays_actual_finite_field_equation() -> None:
    body = _latex(PrimeCurve(7, 0, 2)._repr_latex_())

    assert "y^{2}" in body and "x^{3}" in body
    assert r"\mathbb{F}_{7}" in body


def test_ml_admg_svg_escapes_user_labels_and_distinguishes_edge_directions() -> None:
    label = "A<em>&\"'"
    graph = causal.Admg([label, "B"], [(label, "B")], [(label, "B")])

    svg = _svg(graph._repr_svg_())

    assert {node.text for node in svg.findall("s:g/s:title", _SVG)} == {label, "B"}
    assert {label, "B"} <= set(_svg_labels(svg))
    assert len(svg.findall("s:path", _SVG)) == 2
    assert len(svg.findall("s:polygon", _SVG)) == 3  # One directed and one bidirected edge.
    assert not svg.findall(".//s:em", _SVG)


def test_quantum_circuit_svg_contains_wires_and_controlled_target() -> None:
    circuit = quantum.Circuit(2)
    circuit.h(0)
    circuit.cnot(0, 1)

    svg = _svg(circuit._repr_svg_())

    assert _svg_labels(svg) == ["q0", "q1", "H", "X"]
    wires = svg.findall("s:line", _SVG)
    dots = svg.findall("s:circle", _SVG)
    assert len(svg.findall("s:rect", _SVG)) == 2
    assert len(wires) == 3 and len(dots) == 1
    horizontal = {float(line.attrib["y1"]) for line in wires if line.get("y1") == line.get("y2")}
    assert len(horizontal) == 2
    assert float(dots[0].attrib["cy"]) == min(horizontal)


def test_zx_svg_shows_spiders_and_hadamard_edge_from_circuit() -> None:
    circuit = quantum.Circuit(2)
    circuit.h(0)
    circuit.cnot(0, 1)
    diagram = quantum.ZxDiagram.from_circuit(circuit)

    svg = _svg(diagram._repr_svg_())

    assert {node.text for node in svg.findall("s:g/s:title", _SVG)} == {
        "in 0",
        "in 1",
        "out 0",
        "out 1",
        "Z",
        "X",
    }
    assert _svg_labels(svg).count("H") == 1
    assert len(svg.findall("s:path", _SVG)) == 5
    assert not svg.findall("s:polygon", _SVG)


def test_quantum_density_matrix_latex_preserves_complex_conjugate_entries() -> None:
    density = quantum.DensityMatrix.from_pure([Fraction(3, 5), 0], [0, Fraction(4, 5)])

    body = _latex(density._repr_latex_())

    assert body.startswith(r"\rho = \begin{bmatrix}")
    assert r"& -\frac{12}{25}\,\mathrm{i} \\ \frac{12}{25}\,\mathrm{i} &" in body


def test_hep_dirac_trace_latex_keeps_metric_factor_and_index_variance() -> None:
    body = _latex(sr.hep.dirac_trace(["mu", "nu"])._repr_latex_())

    assert body.startswith("4")
    assert r"g^{" in body and r"\mu" in body and r"\nu" in body
    assert _latex(sr.hep.dirac_trace(["mu"])._repr_latex_()) == "0"


def test_hep_feynman_graph_svg_keeps_parallel_lines_and_tadpole() -> None:
    graph = sr.hep.FeynmanGraph.from_edges(
        2, [(0, 1, 0), (0, 1, 0), (1, 1, 0)], [(0, "p<&", 0), (1, "q", 0)]
    )

    svg = _svg(graph._repr_svg_())

    assert svg.findtext("s:title", namespaces=_SVG) == "FeynmanGraph"
    assert {node.text for node in svg.findall("s:g/s:title", _SVG)} == {
        "v0",
        "v1",
        "in: p<&",
        "in: q",
    }
    assert "in: p<&" in _svg_labels(svg)
    assert len(svg.findall("s:circle", _SVG)) == 4
    paths = [edge.attrib["d"] for edge in svg.findall("s:path", _SVG)]
    assert len(paths) == len(set(paths)) == 5
    assert len(svg.findall("s:polygon", _SVG)) == 2
    assert sum(" C" in path for path in paths) == 1


def test_string_qseries_latex_keeps_first_nonconstant_term_and_cutoff() -> None:
    body = _latex(amplitudes.eisenstein_qseries(4, 48)._repr_latex_())

    assert "240q" in body.replace(" ", "")
    assert r"\mathcal{O}" in body


def test_gravity_regge_wheeler_latex_displays_exact_wave_equation() -> None:
    equation = bhpt.regge_wheeler_ode(3, 1, 2, Fraction(1, 2))

    body = _latex(equation._repr_latex_())

    assert "y''" in body
    assert r"\frac{11}{108}" in body
    assert body.replace(" ", "").endswith("=0")


def test_qft_wilson_lattice_html_keeps_requested_order() -> None:
    model = lattice.WilsonLattice(2, 4)
    report = _html(model._repr_html_())

    assert report.findtext(".//section/strong") == "Wilson lattice"
    assert _card_rows(report)["Maximum relative order"] == str(model.max_relative_order)


def test_condmat_two_band_latex_expands_pauli_components() -> None:
    body = _latex(topology.TwoBand(0, 1, 2, 3)._repr_latex_())

    assert all(rf"\sigma_{axis}" in body or rf"\sigma_{{{axis}}}" in body for axis in "xyz")
    assert "2" in body and "3" in body


def test_statmech_markov_svg_includes_both_jump_rates() -> None:
    chain = noneq.MarkovChain(2, [noneq.JumpChannel(0, 1, Fraction(2), "3")])

    svg = _svg(chain._repr_svg_())

    assert svg.findtext("s:title", namespaces=_SVG) == "Markov chain"
    assert {node.text for node in svg.findall("s:g/s:title", _SVG)} == {"0", "1"}
    assert {"2", "3"} <= set(_svg_labels(svg))
    assert len(svg.findall("s:path", _SVG)) == len(svg.findall("s:polygon", _SVG)) == 2


def test_continuum_kdv_latex_displays_tau_and_soliton_field() -> None:
    soliton = integrable_pde.kdv_one_soliton(1, 0, sr.E("x"), sr.E("t"))

    body = _latex(soliton._repr_latex_())

    assert r"\tau" in body and soliton.tau.to_latex() in body
    assert soliton.field.to_latex() in body


def test_amo_free_space_latex_preserves_ray_transfer_matrix() -> None:
    body = _latex(optics.AbcdMatrix.free_space(2)._repr_latex_())

    assert r"\begin{bmatrix}" in body and r"\end{bmatrix}" in body
    assert r"1&2\\0&1" in body.replace(" ", "")


def test_mechanics_hamiltonian_latex_displays_legendre_transform() -> None:
    system = mechanics.LagrangianSystem("dq**2 - 3*q**2", [("q", "dq", "ddq")], "t")
    hamiltonian = system.to_hamiltonian(["p"])

    body = _latex(hamiltonian._repr_latex_())

    assert body.startswith("H = ")
    assert hamiltonian.hamiltonian().to_latex() in body


def test_control_routh_html_has_exact_values_in_ordered_power_rows() -> None:
    routh = control.RouthTable([1, 2, Fraction(1, 2)])

    report = _html(routh._repr_html_())

    table = report.find(".//table[thead]")
    assert table is not None
    assert _column_headers(table)[:2] == ["Power", "Column 1"]
    rows = [[cell.text for cell in row] for row in table.findall("tbody/tr")]
    assert len(rows) == 3
    assert rows[-1][:2] == ["$1$", r"$\frac{1}{2}$"]


def test_dsp_filter_latex_displays_transfer_function() -> None:
    filter_ = dsp.DigitalFilter([1], [1, Fraction(-1, 2)])

    body = _latex(filter_._repr_latex_())

    assert body == f"H(z) = {filter_.transfer_function().to_latex()}"


def test_circuit_netlist_html_preserves_terminals_and_branch_name() -> None:
    label = "R<em>&\"'"
    netlist = circuits.Netlist([(label, circuits.Component.resistor((2, 0), Fraction(3, 2)))])

    report = _html(netlist._repr_html_())

    table = report.find(".//table[thead]")
    assert table is not None
    assert _column_headers(table)[:4] == ["Branch", "Component", "Positive", "Negative"]
    rows = [[cell.text for cell in row] for row in table.findall("tbody/tr")]
    assert len(rows) == 1
    assert rows[0][:5] == [label, "Resistor", "2", "0", r"$\frac{3}{2}$"]
    assert not report.findall(".//em")


def test_netlist_svg_includes_voltage_control_only_nodes() -> None:
    netlist = circuits.Netlist([("G", circuits.Component.vccs((1, 0), (3, 2), 2))])

    svg = _svg(netlist._repr_svg_())

    assert {node.text for node in svg.findall("s:g/s:title", _SVG)} == {
        "0 (ground)",
        "1",
        "2",
        "3",
    }
    assert "G: senses V(3, 2)" in _svg_labels(svg)
    assert len(svg.findall("s:path", _SVG)) == 2
    assert len(svg.findall("s:polygon", _SVG)) == 1


def test_crnt_reaction_graph_svg_uses_stoichiometric_complexes() -> None:
    network = crnt.ReactionNetwork([("0 -> 2X+Y", 2), ("2X+Y -> 0", 1)])

    svg = _svg(network._repr_svg_())

    assert {node.text for node in svg.findall("s:g/s:title", _SVG)} == {"∅", "2 X + Y"}
    assert len(svg.findall("s:path", _SVG)) == len(svg.findall("s:polygon", _SVG)) == 2


def test_bio_likelihood_tree_svg_contains_branching_pruning_topology() -> None:
    tree = phylogenetics.LikelihoodTree
    identity = [[1, 0], [0, 1]]
    left = tree.leaf([1, 0])
    right = tree.branch([(identity, tree.leaf([0, 1]))], states=2)
    root = tree.branch([(identity, left), (identity, right)], states=2)

    svg = _svg(root._repr_svg_())

    assert "2" in (svg.findtext("s:title", namespaces=_SVG) or "")
    assert Counter(_svg_labels(svg)) == {"Root": 1, "Branch": 1, "Leaf": 2}
    assert len(svg.findall("s:path", _SVG)) == 3


def test_king_altman_reports_exact_state_weights_and_directed_transitions() -> None:
    transitions = [systems.Transition(0, 1, 2), systems.Transition(1, 0, 3)]
    enzyme = systems.KingAltman.derive(2, transitions, max_steps=20)

    report = _html(enzyme._repr_html_())
    table = report.find(".//table[thead]")
    assert table is not None
    assert _column_headers(table) == ["State", "Tree weight", "Occupancy fraction"]
    assert [[cell.text for cell in row] for row in table.findall("tbody/tr")] == [
        ["E0", "$3$", r"$\frac{3}{5}$"],
        ["E1", "$2$", r"$\frac{2}{5}$"],
    ]

    svg = _svg(enzyme._repr_svg_())
    assert {"T0", "T1"} <= set(_svg_labels(svg))
    assert len(svg.findall("s:path", _SVG)) == 2
    state_centers = {
        node.text: (float(node.attrib["x"]), float(node.attrib["y"]))
        for node in svg.findall("s:g/s:text", _SVG)
    }
    assert state_centers.keys() == {"E0", "E1"}
    targets = []
    for arrow in svg.findall("s:polygon", _SVG):
        tip = tuple(map(float, arrow.attrib["points"].split()[0].split(",")))
        targets.append(min((dist(tip, center), node) for node, center in state_centers.items())[1])
    assert targets == ["E1", "E0"]


@pytest.mark.parametrize(
    "operation",
    [
        pytest.param(lambda: sr.Symbol("x") + 0.5, id="expression-operand"),  # ty: ignore[unsupported-operator]
        pytest.param(lambda: sr.Matrix([[0.5]]), id="matrix-entry"),  # ty: ignore[invalid-argument-type]
        pytest.param(lambda: MetricTensor(Chart(["x"]), [[0.5]]), id="metric-component"),  # ty: ignore[invalid-argument-type]
        pytest.param(lambda: fd_stencil((0, 0.5), 1), id="stencil-node"),  # ty: ignore[invalid-argument-type]
    ],
)
def test_float_rejection_suggests_exact_replacements(operation: Callable[[], object]) -> None:
    with pytest.raises(TypeError, match=r"Python float is not an exact symbolic operand") as error:
        operation()

    assert "Q(1, 2) for 0.5" in str(error.value)
    assert "fractions.Fraction(num, den)" in str(error.value)


def _latex(rendered: str) -> str:
    assert rendered.startswith("$") and rendered.endswith("$") and len(rendered) > 2
    return rendered[1:-1]


def _html(rendered: str) -> ET.Element:
    # The native report helpers emit balanced fragments, sometimes with sibling roots.
    return ET.fromstring(f"<report>{rendered}</report>")


def _column_headers(table: ET.Element) -> list[str | None]:
    return [cell.text for cell in table.findall("thead/tr/th[@scope='col']")]


def _card_rows(report: ET.Element) -> dict[str, str]:
    return {
        row.findtext("th[@scope='row']", ""): row.findtext("td", "")
        for row in report.findall(".//section[@class='symrs-card']/table/tbody/tr")
    }


def _svg(rendered: str | None) -> ET.Element:
    assert rendered is not None
    root = ET.fromstring(rendered)
    assert root.tag == f"{{{_SVG['s']}}}svg"
    assert root.attrib["role"] == "img"
    assert root.findtext("s:title", namespaces=_SVG)
    return root


def _svg_labels(svg: ET.Element) -> list[str]:
    return [node.text for node in svg.findall(".//s:text", _SVG) if node.text is not None]
