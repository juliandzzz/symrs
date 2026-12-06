"""Public hub checks; the domain suites exercise each format in depth."""

from __future__ import annotations

import subprocess
import sys
import textwrap

import pytest
import symrs
from symrs import E, S, circuits, core, hep, interop, mechanics, qft, quantum, sparse_ad, verify


def test_hub_exports_the_original_domain_api() -> None:
    owners = {
        core: "parse_mathematica to_mathematica to_mathml",
        hep: (
            "parse_kira_tables parse_fire_tables to_form_expr from_form_expr tensor_to_form "
            "dirac_chain_to_form LhefInit LhefProcess LhefParticle LhefEvent read_lhef write_lhef UfoModel"
        ),
        qft.lattice: (
            "LimeRecord decode_lime encode_lime IldgFormat ScidacChecksum "
            "ChromaConfig LatticeExchange ExchangeOperator CorrelatorSeries"
        ),
        quantum: "npa_to_sdpa_sparse parse_sdpa_solution SdpaSolution",
        verify: "parse_smtlib2 export_smtlib2 SmtLib2Script",
        sparse_ad: (
            "MpsLinearProgram export_mps parse_mps NlpEvaluator SparseMatrixEvaluator IpoptProblemAdapter"
        ),
        mechanics: "UrdfModel UrdfJointLimits UrdfSerialChain",
        circuits: "SpiceNetlist",
    }
    expected = {"to_sympy", "from_sympy"}
    for owner, names in owners.items():
        for name in names.split():
            assert getattr(interop, name) is getattr(owner, name), name
            expected.add(name)

    assert "interop" in symrs.__all__
    assert len(interop.__all__) == len(expected)
    assert set(interop.__all__) == expected


def test_hub_imports_without_optional_dependencies() -> None:
    script = textwrap.dedent("""\
        import sys

        sys.modules["sympy"] = None
        sys.modules["scipy"] = None

        import symrs

        expr = symrs.interop.parse_mathematica("x^2")
        assert expr == symrs.S("x")**2
        assert callable(symrs.interop.to_sympy)
        assert callable(symrs.interop.from_sympy)
        problem = symrs.sparse_ad.NlpProblem(["x"], "x**2")
        assert symrs.interop.IpoptProblemAdapter(problem).gradient([3]) == [6.0]
        """)
    subprocess.run([sys.executable, "-c", script], check=True)


def test_mathematica_round_trip_and_mathml_export() -> None:
    expr = interop.parse_mathematica("x^2 + 1/3")

    assert interop.parse_mathematica(interop.to_mathematica(expr)) == expr
    assert "<msup><mi>x</mi><mn>2</mn></msup>" in interop.to_mathml(expr)


def test_sympy_round_trip() -> None:
    sympy = pytest.importorskip("sympy")
    expr = S("x") ** 2 + E("1/3")

    converted = interop.to_sympy(expr)
    assert converted == sympy.Symbol("x") ** 2 + sympy.Rational(1, 3)
    assert interop.from_sympy(converted) == expr


def test_form_exports_can_be_parsed() -> None:
    for source in (
        interop.tensor_to_form(hep.metric_tensor("mu", "nu")),
        interop.dirac_chain_to_form(["mu", hep.Momentum("p")]),
    ):
        expr = interop.from_form_expr(source)
        assert interop.from_form_expr(interop.to_form_expr(expr)) == expr


def test_reduction_table_parsers_agree() -> None:
    kira = interop.parse_kira_tables("{tad[2] -> tad[1]*((d-2)/2)}", "tad")
    fire = interop.parse_fire_tables(
        '{{{19, {{7, "(d-2)/2"}}}}, {{19, {0, {2}}}, {7, {0, {1}}}}}', 0
    )

    assert kira == fire == {(2,): {(1,): E("(d-2)/2").expand()}}


def test_lhef_round_trip() -> None:
    momentum = hep.FourMomentum(1.0, (0.0, 0.0, 1.0))
    particle = interop.LhefParticle(11, -1, (0, 0), (0, 0), momentum, 0.0)
    event = interop.LhefEvent(1, 1.0, [particle])
    process = interop.LhefProcess(1, 1.0, 0.0, 1.0)
    init = interop.LhefInit((11, -11), (1.0, 1.0), 4, [process])

    text = interop.write_lhef(init, [event])
    parsed_init, events = interop.read_lhef(text)
    assert interop.write_lhef(parsed_init, events) == text


def test_ufo_loader_returns_hub_model_type() -> None:
    model = hep.Model.from_ufo_sources(
        "minimal",
        {
            "particles.py": (
                'a = Particle(name="photon", antiname="photon", pdg_code=22, spin=3, color=1, mass=0)'
            ),
            "vertices.py": "",
        },
    )
    assert isinstance(model, interop.UfoModel)


def test_sdpa_problem_round_trip_and_report_import() -> None:
    moments = quantum.NpaMatrix.for_chsh("1")
    text = interop.npa_to_sdpa_sparse(moments, quantum.tilted_chsh_terms(0.0))
    assert quantum.SdpProblem.from_sdpa_sparse(text).to_sdpa_sparse() == text

    report = interop.parse_sdpa_solution("""\
phase.value = pdOPT
Iteration = 12
gap = 0.3
objValPrimal = -5.7
objValDual = -6.0
p.feas.error = 1e-8
d.feas.error = 2e-8
xVec = {1.9}
xMat = {{0.1}}
yMat = {{3.0}}
""")
    assert isinstance(report, interop.SdpaSolution)
    assert report.primal == [3.0]


def test_smtlib_script_round_trip() -> None:
    text = interop.export_smtlib2([verify.Ge("x", 0)], include_get_model=True)
    parsed = interop.parse_smtlib2(text)

    assert isinstance(parsed, interop.SmtLib2Script)
    exported = interop.export_smtlib2(parsed.assertions, include_get_model=parsed.include_get_model)
    assert exported == text


def test_linear_program_round_trips_as_mps() -> None:
    problem = interop.MpsLinearProgram(
        "LP", [("X", 2.0, 0.0, 3.0)], [("CAP", "L", 2.0, [(0, 1.0)])]
    )
    text = interop.export_mps(problem)

    assert interop.export_mps(interop.parse_mps(text)) == text


def test_hub_compiled_evaluators_and_ipopt_share_derivative_conventions() -> None:
    problem = sparse_ad.NlpProblem(["x"], "x**2", inequalities=["x**2 - 1"])
    evaluator = problem.compile_numeric()
    matrix = sparse_ad.sparse_jacobian(["x**2 - 1"], ["x"]).compile_numeric(["x"])
    adapter = interop.IpoptProblemAdapter(problem)

    assert isinstance(evaluator, interop.NlpEvaluator)
    assert isinstance(matrix, interop.SparseMatrixEvaluator)
    expected = [6.0]
    assert matrix.values([3.0]) == expected
    assert evaluator.jacobian_values([3.0]) == expected
    assert adapter.jacobian([3.0]) == expected


def test_hub_urdf_classes_preserve_joint_limits_and_chain_coordinates() -> None:
    robot = interop.UrdfModel.from_xml("""\
<robot name="arm">
  <link name="base"/><link name="tip"/>
  <joint name="hinge" type="revolute">
    <parent link="base"/><child link="tip"/>
    <axis xyz="0 0 1"/><limit lower="-1" upper="1" effort="10" velocity="1"/>
  </joint>
</robot>
""")
    limits = robot.joint_limits("hinge")
    chain = robot.to_serial_chain()

    assert isinstance(limits, interop.UrdfJointLimits)
    assert limits.position == (-1, 1)
    assert isinstance(chain, interop.UrdfSerialChain)
    assert chain.coordinate_names == ["hinge"]


def test_hub_spice_type_preserves_named_nodes_across_round_trip() -> None:
    deck = circuits.Netlist.from_spice("Resistor\nVin in 0 DC 1\nR1 in 0 1k\n.end")
    restored = circuits.Netlist.from_spice(deck.to_spice())

    assert isinstance(restored, interop.SpiceNetlist)
    assert restored.node("in") == deck.node("in")
