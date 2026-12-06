"""SymRS demo: relativity, abstract tensors, quantum physics, and symbolic PDEs."""

from __future__ import annotations

from fractions import Fraction
from math import isclose, sqrt

from symrs import E, pi
from symrs.diffgeom import (
    AdmDecomposition,
    Chart,
    DifferentialForm,
    MetricTensor,
    NullTetrad,
    PetrovType,
    covariant_divergence,
    f_r,
)
from symrs.pde import (
    SolvedJetEquation,
    fd_stencil,
    fem_element,
    separate_pde,
    solve_characteristics,
)
from symrs.quantum import (
    Circuit,
    DensityMatrix,
    ExactLindbladian,
    KrausMap,
    NpaMatrix,
    Orbital,
    PauliString,
    SqExpr,
    StabilizerCode,
    StabilizerTableau,
    bb84_key_rate,
    bch,
    clebsch_gordan,
    jordan_wigner,
    schrieffer_wolff,
    solve_npa_bound,
    tilted_chsh_terms,
    verify_tsirelson_sos,
    wigner_6j,
)
from symrs.tensor import (
    Index,
    SignedPermutation,
    TensorFactor,
    TensorHead,
    TensorProduct,
    TensorSum,
    Variance,
    YoungProjector,
    YoungTableau,
)


def main() -> None:
    _demo_geometry()
    _demo_abstract_tensors()
    _demo_many_body()
    _demo_circuits_and_codes()
    _demo_open_quantum_systems()
    _demo_qkd()
    _demo_pde()


def _demo_geometry() -> None:
    print("General relativity and exterior calculus")
    schw = MetricTensor.schwarzschild("M")
    curvature = schw.curvature()
    assert curvature.ricci.is_zero() and curvature.einstein().is_zero()
    print(
        "  Schwarzschild vacuum: Ricci = Einstein = 0, "
        f"K = {curvature.kretschmann().without_conditions()}"
    )

    # Principal null tetrad on the Schwarzschild exterior, off the polar axes (M > 0).
    f = -schw.component(0, 0)
    r = E("r")
    u, v = 1 / (2 * r), 1 / (2 * r * E("sin(theta)"))
    m = [(0, 0), (0, 0), (u, u), (-v, v)]
    tetrad = NullTetrad(
        schw,
        [1 / f, 1, 0, 0],
        [Fraction(1, 2), -f / 2, 0, 0],
        m,
        [(re, -im) for re, im in m],
    )
    weyl = tetrad.weyl_scalars(curvature)
    psi2, psi2_imag = weyl.components[2]
    assert weyl.petrov_type() == PetrovType.D
    assert (psi2 + E("M/r**3")).is_zero() and psi2_imag.is_zero()
    print(f"  Petrov type D: Ψ₂ = {psi2.without_conditions()}")

    adm = AdmDecomposition(schw, 0)
    assert adm.shift.is_zero() and adm.extrinsic_curvature.is_zero()
    assert adm.hamiltonian_constraint().is_zero() and adm.momentum_constraint().is_zero()
    print(
        f"  ADM: lapse = {adm.lapse.without_conditions()}, "
        "shift = K_ij = 0, vacuum constraints vanish"
    )

    # Spatially flat FLRW with a(t) = 1 + t² has nonconstant scalar curvature.
    t = E("t")
    a_squared = (1 + t**2) ** 2
    flrw = MetricTensor(
        Chart(["t", "x", "y", "z"]),
        [[-1, 0, 0, 0], [0, a_squared, 0, 0], [0, 0, a_squared, 0], [0, 0, 0, a_squared]],
    )
    equations = f_r(flrw, "R + alpha*R**2", "R")
    e_tt = equations.component((0, 0)).subs({t: 0})
    assert (e_tt + E("72*alpha")).is_zero()
    assert covariant_divergence(flrw, equations).is_zero()
    print(f"  FLRW f(R) = R + alpha*R^2: E_tt(0) = {e_tt.without_conditions()}, divergence = 0")

    sphere = MetricTensor.sphere2()
    print(
        f"  Unit 2-sphere: R = {sphere.ricci_scalar().without_conditions()}, "
        f"K = {sphere.kretschmann_scalar().without_conditions()}"
    )
    omega = DifferentialForm(sphere.chart, 1, {(0,): E("cos(theta)*phi"), (1,): E("sin(theta)")})
    assert omega.exterior_derivative().exterior_derivative().is_zero()
    print("  Exterior calculus on S²: d(dω) = 0")


def _demo_abstract_tensors() -> None:
    print("\nAbstract tensor algebra")
    riemann = TensorHead.riemann("R")
    bianchi = TensorSum(
        (1, TensorProduct([TensorFactor(riemann, [Index.covariant(i) for i in slots])]))
        for slots in ("abcd", "acdb", "adbc")
    )
    assert bianchi.canonicalize().is_zero()
    print("  First Bianchi identity: R_abcd + R_acdb + R_adbc = 0")

    # Work directly with R_ab^cd: each pair is antisymmetric, but their variances differ.
    down, up = Variance.Covariant, Variance.Contravariant
    mixed_riemann = TensorHead(
        "R",
        [down, down, up, up],
        [SignedPermutation([1, 0, 2, 3], -1), SignedPermutation([0, 1, 3, 2], -1)],
    )

    def cycle(*slots: str) -> TensorProduct:
        return TensorProduct(
            [
                TensorFactor(
                    mixed_riemann, [Index(a, down), Index(b, down), Index(c, up), Index(d, up)]
                )
                for a, b, c, d in slots
            ]
        )

    cubic = cycle("abcd", "cdef", "efab")
    flipped = cycle("uvwx", "stuv", "xwst")  # Relabeled, reordered, and antisymmetrically flipped.
    assert not TensorSum([(1, cubic)]).canonicalize().is_zero()
    assert TensorSum([(1, cubic), (1, flipped)]).canonicalize().is_zero()
    print("  Butler-Portugal: R_ab^cd R_cd^ef R_ef^ab cancels its signed reexpression")

    slots = list("abcd")
    head = TensorHead("T", [down] * 4)
    tensor = TensorSum([(1, TensorProduct([TensorFactor(head, [Index(i, down) for i in slots])]))])
    projector = YoungProjector(YoungTableau([[0, 2], [1, 3]]), slots)
    projected = projector.project(tensor)
    assert len(projected.terms) == 16
    assert projector.project(projected).canonicalize() == projected.canonicalize()
    print(f"  Young projector (2,2): {len(projected.terms)} terms, P²T = PT")


def _demo_many_body() -> None:
    print("\nQuantum many-body algebra")
    occ = Orbital.concrete(0, space="occupied")
    cdag, c_op = SqExpr.create(occ), SqExpr.annihilate(occ)
    print(f"  Fermi-vacuum VEV <HF|c^dag c|HF> = {(cdag * c_op).wick_vev('fermi').scalar_value()}")
    bch3 = bch("A", "B", 3)
    print(f"  BCH order-3 terms: {[(args, str(coef)) for args, coef in bch3]}")
    print(
        f"  Exact CG <1/2,1/2; 1/2,1/2 | 1,1> = {clebsch_gordan((1, 1, 2), (1, 1, 2))}, "
        f"Wigner 6j = {wigner_6j(((2, 2, 2), (2, 2, 2)))}"
    )

    create = SqExpr.create(Orbital.concrete(1))
    mapped = jordan_wigner(create, qubits=2)
    half = E("1/2")
    assert {(word.letters, word.phase): coef for word, coef in mapped.terms()} == {
        ("ZX", "1"): half,
        ("ZY", "-i"): half,
    }
    print("  Jordan-Wigner: c†₁ = (Z⊗X - i Z⊗Y)/2")

    gap = E("Delta")
    sw = schrieffer_wolff([gap, 0], [[0, 2], [2, 0]], [0, 1])
    _, _, second_order, _ = sw.effective()
    shift = 4 / gap
    assert second_order == [[shift, E(0)], [E(0), -shift]]
    assert sw.domain_conditions == [(None, [gap])]
    print("  Schrieffer-Wolff: second-order energy shifts ±4/Δ for a nonzero gap Δ")


def _demo_circuits_and_codes() -> None:
    print("\nQuantum circuits, ZX calculus, and error correction")
    tab = StabilizerTableau(2)
    tab.apply("h", 0)
    tab.apply("cnot", 0, 1)
    zz, yy = tab.measurement(PauliString("ZZ")), tab.measurement(PauliString("YY"))
    print(f"  Bell stabilizer measurements: <ZZ>={zz}, <YY>={yy}")

    circ = Circuit(1)
    theta = E("theta")
    circ.ry(0, theta)
    grad = circ.parameter_shift_gradient([[1, 0], [0, -1]], theta)
    print(f"  Parameter-shift d<Z>/dtheta for Ry(theta) at 0.5: {grad.eval_f64({theta: 0.5}):.6f}")

    hh = Circuit(1)
    hh.h(0)
    hh.h(0)
    zx = hh.to_zx()
    zx.simplify()
    assert zx.to_matrix() == hh.unitary()
    print("  ZX simplification: H*H preserves the circuit unitary")

    tt = Circuit(1)
    tt.phase(0, pi / 4)
    tt.phase(0, pi / 4)
    optimized = tt.to_zx()
    counts = optimized.optimize_t_count()
    assert (counts.t_before, counts.t_after) == (2, 0)
    assert optimized.clifford_t_tensor_eq(tt.to_zx())
    print(f"  ZX fusion T*T = S: T-count {counts.t_before} → {counts.t_after}, tensor unchanged")

    checks = [[0, 0, 0, 1, 1, 1, 1], [0, 1, 1, 0, 0, 1, 1], [1, 0, 1, 0, 1, 0, 1]]
    code = StabilizerCode.from_css(7, checks, checks)
    n, k, d = code.qubit_count, code.logical_qubit_count, code.distance()
    assert (n, k, d) == (7, 1, 3)
    ((logical_x, logical_z),) = code.logical_pairs
    assert not logical_x.commutes_with(logical_z)
    print(
        f"  Steane [[{n},{k},{d}]] CSS code: logical X = {logical_x.letters}, Z = {logical_z.letters}"
    )


def _demo_open_quantum_systems() -> None:
    print("\nOpen quantum systems")
    bell_dm = DensityMatrix.from_pure(["(1/2)**(1/2)", 0, 0, "(1/2)**(1/2)"])
    reduced = bell_dm.partial_trace([2, 2], [1])
    damp = KrausMap.amplitude_damping(Fraction(1, 4))
    damped = reduced.apply_channel(damp)
    print(
        f"  Bell reduced purity={reduced.purity()}, damped purity={damped.purity()}, "
        f"amplitude damping TP={damp.is_trace_preserving()}"
    )

    jump = [[0, 1], [0, 0]]  # |0><1|
    generator = ExactLindbladian.with_rates([[0, 0], [0, 0]], [(Fraction(3, 2), jump)])
    zero = (E(0), E(0))
    ground = [[(E(1), E(0)), zero], [zero, zero]]
    assert generator.steady_state() == ("unique", ground)
    print("  Lindblad decay (rate 3/2): unique steady state |0><0|")


def _demo_qkd() -> None:
    print("\nQuantum key distribution and Bell bounds")
    print(f"  BB84(Q)={str(bb84_key_rate('Q')).split(' where ')[0]}")
    moments = NpaMatrix.for_chsh("1+AB")
    assert verify_tsirelson_sos()
    print(
        f"  NPA CHSH level-1+AB moment matrix dim={moments.dimension}, exact Tsirelson SOS verified"
    )

    solution = solve_npa_bound(moments, tilted_chsh_terms(0.0))
    witness, bound = -solution.primal_objective, -solution.dual_objective
    expected = 2 * sqrt(2)
    assert all(isclose(value, expected, rel_tol=0, abs_tol=1e-7) for value in (witness, bound))
    print(f"  Pure-Rust SDP: CHSH witness = {witness:.9f}, upper bound ≈ {bound:.9f} (2√2)")


def _demo_pde() -> None:
    print("\nSymbolic PDE symmetries and FD/FEM code generation")
    char_sol = solve_characteristics((2, 1, 0), "x^2 + 1")
    print(f"  Characteristics u_t + 2*u_x = 0, u(x,0)=x^2+1 -> u(x,t) = {char_sol.expression}")
    sep = separate_pde("heat", "k^2", coefficient="alpha")
    print(f"  Separated 1D heat equation temporal operator: {sep.second_factor_operator}")
    heat_eq = SolvedJetEquation("alpha*u_xx")
    syms = heat_eq.point_symmetries(degree=2)
    print(f"  1D heat equation degree-<=2 Lie point symmetry generators found: {len(syms)}")

    stencil = fd_stencil([-2, -1, 0, 1, 2], 2)
    print(
        f"  4th-order d^2/dx^2 Fornberg weights: {stencil.weights}, order={stencil.truncation_order}"
    )
    tri = fem_element("triangle_p1")
    print(f"  2D P1 reference triangle FEM stiffness[0] = {tri.stiffness[0]}")
    c_src = tri.emit_kernel("c99", form="stiffness")
    print(f"  Emitted C99 FEM assembly kernel ({len(c_src)} bytes)")


if __name__ == "__main__":
    main()
