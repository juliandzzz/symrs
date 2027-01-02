"""Exchange solver and engineering formats without running external executables."""

from __future__ import annotations

from math import isclose, sqrt
from xml.etree import ElementTree

from symrs import E, Q, S, interop, polynomial, trigsimp
from symrs.circuits import Netlist, Probe
from symrs.hep import FourMomentum, IbpReductionCache, IntegralFamily
from symrs.quantum import Circuit, NpaMatrix, SdpProblem, ZxDiagram, tilted_chsh_terms
from symrs.sparse_ad import NlpProblem
from symrs.verify import Eq, Gt, SmtSolver


def main() -> None:
    expressions()
    hep_exchange()
    quantum_exchange()
    verification_and_optimization()
    robot_dynamics()
    circuit_transfers()
    binary_streams_and_proof_witnesses()


def expressions() -> None:
    print("=== 1. Mathematica & Presentation MathML ===")
    expr = interop.parse_mathematica("Sin[x]^2 + 1/3")
    wolfram = interop.to_mathematica(expr)
    assert interop.parse_mathematica(wolfram) == expr
    mathml = interop.to_mathml(expr)
    assert ElementTree.fromstring(mathml).tag == "{http://www.w3.org/1998/Math/MathML}math"
    print(f"  Mathematica round trip: {wolfram}; MathML document: {len(mathml)} characters")


def hep_exchange() -> None:
    print("\n=== 2. Kira, FIRE, FORM & Les Houches events ===")
    family = IntegralFamily.massive_tadpole(1)
    families, kinematics = family.to_kira_yaml("tadpole")
    assert 'name: "tadpole"' in families and "kinematics:" in kinematics
    print("  Kira configuration: integralfamilies.yaml and kinematics.yaml for a massive tadpole")

    kira = interop.parse_kira_tables("{tadpole[2] -> tadpole[1]*((d-2)/2)}", "tadpole")
    fire = interop.parse_fire_tables(
        '{{{19, {{7, "(d-2)/2"}}}}, {{19, {0, {2}}}, {7, {0, {1}}}}}', 0
    )
    assert kira == fire
    cache = IbpReductionCache()
    cache.import_and_verify_tables(family, kira, specialization={"d": 6})
    assert cache.lookup(family, (2,), specialization={"d": 6}) == {(1,): 2}
    print(f"  FIRE and Kira agree on I(2) = ({kira[(2,)][(1,)]}) I(1); cache verified at d=6")

    expr = interop.from_form_expr("(2/3)*p2.p1 + i_*g_(1,mu,p1,5_);")
    form = interop.to_form_expr(expr)
    assert interop.from_form_expr(form) == expr
    print(f"  FORM round trip (scalar product and Dirac chain): {form}")

    init = interop.LhefInit((11, -11), (50.0, 50.0), 4, [interop.LhefProcess(1, 1.0, 0.0, 1.0)])
    particles = [
        interop.LhefParticle(11, -1, (0, 0), (0, 0), FourMomentum(50.0, (0, 0, 50)), 0.0),
        interop.LhefParticle(-11, -1, (0, 0), (0, 0), FourMomentum(50.0, (0, 0, -50)), 0.0),
        interop.LhefParticle(13, 1, (1, 2), (0, 0), FourMomentum(50.0, (50, 0, 0)), 0.0),
        interop.LhefParticle(-13, 1, (1, 2), (0, 0), FourMomentum(50.0, (-50, 0, 0)), 0.0),
    ]
    lhef = interop.write_lhef(init, [interop.LhefEvent(1, 1.0, particles)])
    parsed_init, events = interop.read_lhef(lhef)
    assert '<LesHouchesEvents version="3.0">' in lhef
    assert interop.write_lhef(parsed_init, events) == lhef
    print(f"  LHEF 3.0: {len(events)} e+e- -> mu+mu- event round-tripped")


def quantum_exchange() -> None:
    print("\n=== 3. OpenQASM 3, PyZX, Stim & sparse SDPA ===")
    bell = Circuit.from_openqasm3("""\
OPENQASM 3.0;
include "stdgates.inc";
qubit[2] q;
h q[0];
cx q[0], q[1];
""")
    qasm = bell.to_openqasm3()
    zx = ZxDiagram.from_pyzx_json(bell.to_zx().to_pyzx_json())
    assert Circuit.from_openqasm3(qasm).unitary() == bell.unitary() == zx.to_matrix()
    stim = bell.to_stim().splitlines()
    assert stim == ["H 0", "CX 0 1"]
    print(f"  Bell circuit: OpenQASM and PyZX preserve the unitary; Stim: {'; '.join(stim)}")

    moments = NpaMatrix.for_chsh("1+AB")
    sdpa = interop.npa_to_sdpa_sparse(moments, tilted_chsh_terms(0.0))
    restored = SdpProblem.from_sdpa_sparse(sdpa)
    assert restored.to_sdpa_sparse() == sdpa
    solution = restored.solve()
    # The SDPA formulation minimizes the negative of the CHSH objective.
    primal, dual = -solution.primal_objective, -solution.dual_objective
    assert all(isclose(bound, 2 * sqrt(2), rel_tol=0, abs_tol=1e-7) for bound in (primal, dual))
    print(
        f"  Sparse SDPA (.dat-s) round trip, native CHSH solve: "
        f"primal={primal:.9f}, dual={dual:.9f} (target 2 sqrt(2))"
    )


def verification_and_optimization() -> None:
    print("\n=== 4. SMT-LIB 2, MPS & IPOPT callbacks ===")
    script = interop.export_smtlib2([Eq("x^2", 2), Gt("x", 0)], include_get_model=True)
    parsed = interop.parse_smtlib2(script)
    assert parsed.logic == "QF_NRA"
    assert (
        interop.export_smtlib2(parsed.assertions, include_get_model=parsed.include_get_model)
        == script
    )
    result = SmtSolver(backend="nlsat").solve_smtlib2(script)
    assert result.is_sat and result.model is not None
    assert all(result.model.satisfies(assertion) for assertion in parsed.assertions)
    root = result.model.real("x")
    assert root is not None
    lower, upper = root.isolating_interval
    print(
        f"  {parsed.logic} NLSAT: {result.status}, root of {root.polynomial} in ({lower}, {upper})"
    )

    lp = interop.MpsLinearProgram(
        "COST",
        [("X", 1.0, 0.0, 3.0), ("Y", 2.0, 0.0, None)],
        [("DEMAND", "G", 2.0, [(0, 1.0), (1, 1.0)])],
    )
    mps = interop.export_mps(lp)
    restored = interop.parse_mps(mps)
    assert restored.variables == lp.variables and restored.constraints == lp.constraints
    assert interop.export_mps(restored) == mps
    print(
        f"  MPS round trip: {len(restored.variables)} columns, {len(restored.constraints)} demand row"
    )

    nlp = NlpProblem(["x", "y"], "x^2 + y^2", equalities=["x*y - 1"], inequalities=["1 - x"])
    callbacks = interop.IpoptProblemAdapter(nlp)
    point = [1.0, 1.0]
    assert callbacks.objective(point) == 2.0 and callbacks.constraints(point) == [0.0, 0.0]
    assert callbacks.gradient(point) == [2.0, 2.0]
    rows, cols = callbacks.jacobianstructure()
    jacobian = list(zip(rows, cols, callbacks.jacobian(point), strict=True))
    assert jacobian == [(0, 0, 1.0), (0, 1, 1.0), (1, 0, -1.0)]
    hessian = callbacks.hessian(point, [-2.0, 0.0], 1.0)
    assert hessian == [2.0, -2.0, 2.0]
    print(f"  IPOPT callbacks at (1,1): sparse Jacobian {jacobian}, lower Hessian {hessian}")


def robot_dynamics() -> None:
    print("\n=== 5. URDF to two-link robot dynamics ===")
    robot = interop.UrdfModel.from_xml("""\
<robot name="planar-rr">
  <link name="base"/>
  <link name="upper_arm">
    <inertial><origin xyz="0.5 0 0"/><mass value="1"/>
      <inertia ixx="0.25" ixy="0" ixz="0" iyy="0.25" iyz="0" izz="0.25"/>
    </inertial>
  </link>
  <link name="forearm">
    <inertial><origin xyz="0.5 0 0"/><mass value="1"/>
      <inertia ixx="0.25" ixy="0" ixz="0" iyy="0.25" iyz="0" izz="0.25"/>
    </inertial>
  </link>
  <link name="tool"/>
  <joint name="shoulder" type="continuous">
    <parent link="base"/><child link="upper_arm"/><axis xyz="0 0 1"/>
  </joint>
  <joint name="elbow" type="continuous">
    <parent link="upper_arm"/><child link="forearm"/><origin xyz="1 0 0"/><axis xyz="0 0 1"/>
  </joint>
  <joint name="tool_mount" type="fixed">
    <parent link="forearm"/><child link="tool"/><origin xyz="1 0 0"/>
  </joint>
</robot>
""")
    chain = robot.to_serial_chain()
    assert chain.coordinate_names == ["shoulder", "elbow"]
    tip = chain.forward_kinematics([0, 0]).apply_point((0, 0, 0))
    assert list(tip) == [E(2), E(0), E(0)]
    lagrangian = chain.lagrangian_system([("q1", "dq1", "ddq1"), ("q2", "dq2", "ddq2")])
    mass, _, _ = lagrangian.manipulator_equations()
    reference = E("2 + cos(q2)")
    assert trigsimp((mass[0][0] - reference).expand()).is_zero()
    effort = chain.inverse_dynamics([0, 0], [0, 0], [1, 0])
    assert effort == [E(3), E(1)]
    print(
        f"  URDF {chain.coordinate_names}: M[0,0]={reference}; "
        f"at rest, qdd=(1,0) needs torques ({effort[0]}, {effort[1]})"
    )


def circuit_transfers() -> None:
    print("\n=== 6. SPICE to symbolic modified nodal analysis ===")
    decks = (
        ("RC low-pass\nVin in 0 1\nR1 in out {R}\nC1 out 0 {C}\n.END", "1/(1+s*R*C)"),
        (
            "RLC band-pass\nVin in 0 1\nL1 in mid {L}\nC1 mid out {C}\nR1 out 0 {R}\n.END",
            "R*C*s/(1+R*C*s+L*C*s^2)",
        ),
    )
    for source, expected in decks:
        deck = Netlist.from_spice(source)
        restored = Netlist.from_spice(deck.to_spice())
        gain = restored.netlist.transfer_function(
            restored.source("Vin"), Probe.voltage(restored.node("out"))
        )
        assert (gain - E(expected)).cancel().is_zero()
        print(f"  {restored.title}: H(s) = {gain}")


def binary_streams_and_proof_witnesses() -> None:
    print("\n=== 7. Lattice/polytope formats, SYMS binary streams & ProofWitness Lean 4 ===")
    rows = [[2**128, -1], [1, 0]]
    assert interop.parse_fplll(interop.export_fplll(rows)) == rows
    assert interop.parse_normaliz(interop.export_normaliz("vertices", rows)) == ("vertices", rows)
    assert interop.parse_polymake(interop.export_polymake("vertices", rows)) == ("vertices", rows)

    encoder = interop.StreamEncoder()
    decoder = interop.StreamDecoder()
    x = S("x")
    expr = (x**3 + 1) / x
    frame1 = encoder.encode_expr(expr)
    frame2 = encoder.encode_expr(expr)
    assert frame1.startswith(b"SYMS") and len(frame2) < len(frame1)
    assert decoder.decode_expr(frame1).conditions == expr.conditions
    assert decoder.decode_expr(frame2) == expr
    poly = polynomial(x**2 + Q(1, 7), [x])
    assert decoder.decode_polynomial(encoder.encode_polynomial(poly)).to_expr() == poly.to_expr()

    witness = {
        "kind": "ball",
        "version": 1,
        "variables": [],
        "payload": {"bounds": [[0, 1], [1, 1]], "inputs": [], "polynomial": []},
    }
    proof_json = interop.export_proof_witness(witness)
    lean_proof = interop.export_proof_lean4(witness)
    assert "theorem symrs_enclosure" in lean_proof
    assert interop.parse_proof_witness(decoder.decode_proof(encoder.encode_proof(proof_json))) == witness
    print(
        f"  fplll/Normaliz/polymake exact big-int round-trips ok; "
        f"SYMS frames {len(frame1)} B -> {len(frame2)} B (dict-compressed); "
        f"ProofWitness Lean 4 ({len(lean_proof)} B)"
    )


if __name__ == "__main__":
    main()
