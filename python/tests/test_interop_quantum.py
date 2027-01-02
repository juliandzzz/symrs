"""Circuit, stabilizer-code and semidefinite-solver wire formats."""

import json
from math import sqrt

import pytest
from symrs import E, pi
from symrs import quantum as q


def test_openqasm3_round_trip_with_symbolic_angle_and_global_phase():
    circuit = q.Circuit(2)
    circuit.h(0)
    circuit.rx(1, E("theta") / 2)
    circuit.phase(0, -pi / 4)
    circuit.cnot(0, 1)
    circuit.cz(1, 0)
    circuit.add_global_phase(pi / 8)

    source = circuit.to_openqasm3()
    restored = q.Circuit.from_openqasm3(source)

    assert source.startswith('OPENQASM 3.0;\ninclude "stdgates.inc";\n')
    assert "qubit[2] q;" in source
    assert restored.to_openqasm3() == source
    assert restored.unitary() == circuit.unitary()


def test_openqasm3_export_parses_with_the_reference_grammar():
    openqasm3 = pytest.importorskip("openqasm3.parser")
    circuit = q.Circuit(1)
    circuit.rx(0, E("theta") / 2)
    circuit.add_global_phase(pi / 8)

    assert openqasm3.parse(circuit.to_openqasm3()).version == "3.0"


def test_qasm2_qreg_and_swap_use_the_existing_gate_basis():
    circuit = q.Circuit.from_openqasm3(
        'OPENQASM 2.0; include "qelib1.inc"; qreg r[2]; x r[0]; swap r[0],r[1];'
    )
    assert circuit.statevector() == [E(0), E(0), E(1), E(0)]


def test_openqasm3_rejects_nonunitary_or_out_of_range_input():
    with pytest.raises(ValueError):
        q.Circuit.from_openqasm3("OPENQASM 3.0; qubit[1] q; measure q[0];")
    with pytest.raises(ValueError):
        q.Circuit.from_openqasm3("OPENQASM 3.0; qubit[1] q; x q[1];")


def test_pyzx_json_round_trips_hadamard_edges_and_the_scalar():
    circuit = q.Circuit(2)
    circuit.h(1)
    circuit.cnot(1, 0)
    circuit.rz(0, pi / 4)
    circuit.add_global_phase(pi / 4)
    before = circuit.to_zx()

    document = before.to_pyzx_json()
    after = q.ZxDiagram.from_pyzx_json(document)

    assert {"wire_vertices", "node_vertices", "undir_edges", "scalar"} <= json.loads(
        document
    ).keys()
    assert before.clifford_t_tensor_eq(after)
    assert after.to_matrix() == circuit.unitary()


@pytest.fixture
def pyzx_quantomatic():
    pyzx = pytest.importorskip("pyzx")
    if pyzx.__version__ != "0.10.6":
        pytest.skip("external Quantomatic JSON checks use PyZX 0.10.6")
    return pyzx


def test_pyzx_legacy_reader_preserves_the_emitted_tensor(pyzx_quantomatic):
    circuit = q.Circuit(1)
    circuit.h(0)
    circuit.rz(0, pi / 4)
    circuit.add_global_phase(pi / 8)

    graph = pyzx_quantomatic.Graph.from_json(circuit.to_zx().to_pyzx_json())
    root = (1 + 1j) / sqrt(2)
    assert graph.to_matrix().tolist() == [
        [pytest.approx(1 / sqrt(2)), pytest.approx(1 / sqrt(2))],
        [pytest.approx(root / sqrt(2)), pytest.approx(-root / sqrt(2))],
    ]
    assert q.ZxDiagram.from_pyzx_json(graph.to_json()).to_matrix() == circuit.unitary()


@pytest.mark.parametrize("hadamard", [False, True])
def test_pyzx_boundary_cap_contracts_in_legacy_tensor_evaluator(pyzx_quantomatic, hadamard):
    pyzx = pyzx_quantomatic
    graph = pyzx.Graph()
    a = graph.add_vertex(pyzx.VertexType.BOUNDARY, 0, 0)
    b = graph.add_vertex(pyzx.VertexType.BOUNDARY, 1, 0)
    graph.set_inputs((a, b))
    graph.add_edge((a, b), pyzx.EdgeType.HADAMARD if hadamard else pyzx.EdgeType.SIMPLE)

    source = q.ZxDiagram.from_pyzx_json(graph.to_json()).to_pyzx_json()
    tensor = pyzx.tensor.tensorfy_naive(pyzx.Graph.from_json(source))
    expected = [1 / sqrt(2)] * 3 + [-1 / sqrt(2)] if hadamard else [1, 0, 0, 1]
    assert tensor.ravel().tolist() == pytest.approx(expected)


def test_pyzx_json_rejects_unrepresentable_diagrams_and_malformed_text():
    circuit = q.Circuit(1)
    circuit.rz(0, E("angle"))
    with pytest.raises(ValueError):
        circuit.to_zx().to_pyzx_json()
    with pytest.raises(ValueError):
        q.ZxDiagram.from_pyzx_json('{"wire_vertices":')


def test_stim_clifford_export_and_nonclifford_error():
    circuit = q.Circuit(2)
    circuit.h(0)
    circuit.phase(0, pi / 2)
    circuit.cnot(0, 1)
    circuit.cz(0, 1)
    assert circuit.to_stim().splitlines() == ["H 0", "S 0", "CX 0 1", "CZ 0 1"]

    circuit.phase(1, pi / 4)
    with pytest.raises(ValueError, match="exact Clifford angle"):
        circuit.to_stim()


def test_stim_memory_export_checks_signs_and_logical_basis():
    generators = [q.PauliString("XXI"), q.PauliString("IIZ", "-1")]
    code = q.StabilizerCode.from_stabilizers(3, generators)
    source = code.to_stim()
    assert source == code.to_stim("Z")
    assert source != code.to_stim("X")
    assert source.count("MPP X0*X1\n") == 2
    assert source.count("M !2\n") == 2
    assert source.count("DETECTOR rec[-1] rec[-4]\n") == 2
    assert "OBSERVABLE_INCLUDE(0) rec[-1] rec[-4]" in source
    with pytest.raises(ValueError, match="basis must be X or Z"):
        code.to_stim("Y")  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize("basis", ["X", "Z"])
def test_stim_memory_detectors_are_deterministic_in_stim(basis):
    stim = pytest.importorskip("stim")
    code = q.StabilizerCode.from_stabilizers(
        5, [q.PauliString(word) for word in ("XZZXI", "IXZZX", "XIXZZ", "ZXIXZ")]
    )
    circuit = stim.Circuit(code.to_stim(basis))

    assert circuit.num_detectors == 4
    assert circuit.num_observables == 1
    circuit.detector_error_model()
    assert not circuit.compile_detector_sampler().sample(32, append_observables=True).any()

    ((logical_x, logical_z),) = code.logical_pairs
    error = logical_z if basis == "X" else logical_x
    noise = "".join(
        f"{pauli}_ERROR(1) {index}\n" for index, pauli in enumerate(error.letters) if pauli != "I"
    )
    noisy = stim.Circuit(code.to_stim(basis).replace("TICK\n", f"TICK\n{noise}", 1))
    samples = noisy.compile_detector_sampler().sample(32, append_observables=True)
    assert not samples[:, :4].any()
    assert samples[:, 4].all()


def test_sdpa_sparse_reimport_solves_chsh_at_tsirelson_bound():
    moments = q.NpaMatrix.for_chsh("1+AB")
    source = q.npa_to_sdpa_sparse(moments, q.tilted_chsh_terms(0.0))
    imported = q.SdpProblem.from_sdpa_sparse(source)
    solution = imported.solve()

    assert imported.to_sdpa_sparse() == source
    assert abs(-solution.primal_objective - 2 * sqrt(2)) < 1e-7
    assert abs(-solution.dual_objective - 2 * sqrt(2)) < 1e-7


def test_sdpa_sparse_npa_constraints_survive_export():
    moments = q.NpaMatrix.for_chsh("1")
    terms = q.tilted_chsh_terms(0.0)
    source = q.npa_to_sdpa_sparse(
        moments, terms, constraints=[([([("B", 0), ("A", 0)], 1.0)], 0.0)]
    )

    solution = q.SdpProblem.from_sdpa_sparse(source).solve()
    assert abs(-solution.dual_objective - 1.5 * sqrt(3)) < 1e-7


def test_sdpa_solution_swaps_and_negates_native_objective_values():
    solution = q.parse_sdpa_solution("""\
phase.value  = pdOPT
   Iteration = 12
        gap  = +3.0e-1
objValPrimal = -5.7e0
objValDual   = -6.0e0
p.feas.error = +1.0e-8
d.feas.error = +2.0e-8
xVec =
{+1.9e0}
xMat =
{ {+1.0e-1} }
yMat =
{ {+3.0e0} }
""")

    assert isinstance(solution, q.SdpaSolution)
    assert solution.dimension == 1
    assert solution.primal == [3.0]
    assert solution.dual == [1.9]
    assert solution.slack == [0.1]
    assert solution.primal_objective == 6.0
    assert solution.dual_objective == 5.7
    assert solution.duality_gap == 0.3
    assert solution.primal_feasibility_error == 2e-8
    assert solution.dual_feasibility_error == 1e-8
    assert solution.iterations == 12


def test_sdpa_sparse_and_solution_reject_malformed_input():
    with pytest.raises(ValueError):
        q.SdpProblem.from_sdpa_sparse("1\n1\n2\n{1}\n0 1 1 3 2.5\n")
    with pytest.raises(ValueError):
        q.parse_sdpa_solution("not an SDPA report")
