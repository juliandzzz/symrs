"""Exact SymRS examples in algebra, geometry, differential equations, and cryptography."""

from __future__ import annotations

from fractions import Fraction

from symrs import E, Eq, exists, ode, pde, symbols
from symrs.clifford import MetricSignature, Multivector, Pga3d
from symrs.commutative import (
    NcPolynomial,
    PolynomialIdeal,
    nc_groebner_basis,
    nc_normal_form,
)
from symrs.crypto import (
    AirCircuit,
    CyclotomicRing,
    FiniteExtField,
    LatticeBasis,
    PlonkishCircuit,
    PrimeCurve,
    R1csSystem,
    ReedSolomonCode,
)
from symrs.holonomic import (
    HolonomicFunction,
    diagonal,
    q_binomial,
    q_gosper,
    square_root_asymptotic,
)
from symrs.lie import Irrep, RegularEmbedding, SimpleLieAlgebra
from symrs.real_geometry import try_decompose_sos, wu_prove_theorem


def main() -> None:
    _explore_polynomial_algebra()
    _prove_geometric_claims()
    _work_with_lie_and_clifford_algebras()
    _compute_holonomic_sequences()
    _solve_odes()
    _certify_pdes()
    _compute_cryptographic_examples()
    _certify_lattice_optima()
    _audit_witness_multiplicity()


def _explore_polynomial_algebra() -> None:
    print("1. Commutative algebra and noncommutative Gröbner bases")
    embedded = PolynomialIdeal(["x^2", "x*y"], ["x", "y"])
    comps = embedded.primary_decomposition()
    print(
        f"  <x^2, x*y> Krull dim = {embedded.krull_dimension()}, primary components = {len(comps)}, radical = {embedded.radical().generators}"
    )
    for idx, comp in enumerate(comps, 1):
        print(
            f"    Q_{idx} = {comp.primary.generators}  |  prime = {comp.associated_prime.generators}"
        )
    twisted = PolynomialIdeal(["y - x^2", "z - x^3"], ["x", "y", "z"])
    print(f"  Twisted cubic Hilbert polynomial coeffs: {twisted.hilbert_polynomial().coefficients}")

    # Weyl algebra [x, y] = 1 -> y*x = x*y - 1
    weyl_rel = NcPolynomial([(("y", "x"), 1), (("x", "y"), -1), ((), 1)])
    weyl_gb = nc_groebner_basis([weyl_rel])
    probe = NcPolynomial([(("y", "x", "x"), 1)])
    print(f"  Weyl normal form of y*x^2: {nc_normal_form(probe, weyl_gb).terms}")


def _prove_geometric_claims() -> None:
    print("\n2. Real algebraic geometry: QE, SOS, and Wu's method")
    a, b, c, x, y = symbols("a b c x y")
    qf = exists(x, Eq(a * x**2 + b * x + c, 0)).eliminate_quantifiers()
    assert qf.evaluate({"a": 1, "b": 2, "c": 1}) is True
    assert qf.evaluate({"a": 1, "b": 0, "c": 1}) is False
    print("  QE(exists x: a*x^2+b*x+c=0) verified on discriminant boundary (b^2-4ac >= 0)")

    sos = try_decompose_sos("x^4 + 2*x^2 + 1")
    assert sos.status == "certified"
    print(f"  SOS decomposition certified for x^4 + 2*x^2 + 1: status={sos.status}")

    # Thales' theorem: A=(-1,0), B=(1,0), C=(x,y) on unit circle => AC perp BC
    wu = wu_prove_theorem(["x^2 + y^2 - 1"], "(x + 1)*(x - 1) + y^2", ["x", "y"])
    assert wu.status == "proved"
    print(f"  Wu theorem prover (Thales): status={wu.status}")
    lens = exists(x, exists(y, (y > x**2) & (4 * y < 8 * x - 3)))
    assert lens.decide().is_true
    print("  CAD cross-curve lens (y > x^2 and 4y < 8x - 3): certified True")


def _work_with_lie_and_clifford_algebras() -> None:
    print("\n3. Semisimple Lie algebras and Clifford geometric algebra")
    su3 = SimpleLieAlgebra.A(2)
    adj8 = Irrep.adjoint(su3)
    decomp = adj8.tensor_product(adj8)
    dims = " + ".join(f"{m}*{r.dimension}" if m > 1 else str(r.dimension) for r, m in decomp)
    print(f"  SU(3) 8 x 8 = {dims}")
    e8 = SimpleLieAlgebra.E8()
    print(f"  E8 rank={e8.rank}, dim={e8.dimension}, positive_roots={len(e8.positive_roots)}")
    so10_16 = Irrep(SimpleLieAlgebra.D(5), [0, 0, 0, 0, 1])
    br = so10_16.branch(RegularEmbedding.so10_to_su5())
    print(f"  SO(10) spinor 16 -> SU(5)xU(1): {[(b.dimension, b.charges) for b in br]}")

    pga = MetricSignature.pga3d()
    pt = Pga3d.point((1, 2, 3))
    trans = Pga3d.translator((4, -1, 2))
    moved = trans.sandwich(pt)
    print(
        f"  PGA3D translated point (1,2,3)+(4,-1,2) = {Pga3d.point_coordinates(moved)}  (sig dim={pga.dimension})"
    )
    g3 = MetricSignature.euclidean(3)
    e1, e2 = Multivector.basis_vector(g3, 0), Multivector.basis_vector(g3, 1)
    assert (e1 * e2 + e2 * e1) == Multivector.zero(g3)


def _compute_holonomic_sequences() -> None:
    print("\n4. Holonomic functions, diagonals, and q-Gosper summation")
    central = diagonal("1 / (1 - x - y)")
    print(f"  Diagonal of 1/(1-x-y) first 7 terms (C(2n,n)): {[int(t) for t in central.terms(7)]}")
    cat = HolonomicFunction.catalan_ogf()
    print(f"  Catalan numbers: {[int(t) for t in cat.terms(8)]}")
    print(f"  Gaussian q-binomial [4 choose 2]_q = {q_binomial(4, 2)}")
    asymp = square_root_asymptotic(1, -1, "1 - 4*x", "2*x")
    qg = q_gosper("q * (1 + K)")
    assert qg is not None and qg.verify()
    print(
        f"  Catalan transfer asymptotic exponent={asymp.exponent}, 1/sqrt(pi)={asymp.has_inverse_sqrt_pi}; q-Gosper multiplier={qg.multiplier}"
    )


def _solve_odes() -> None:
    print("\n5. ODEs: Kovacic classification and Lie point symmetry")
    x, y = symbols("x y")
    rational = ode.solve_kovacic(2, 0, x).solution
    quadratic = ode.solve_kovacic(0, -1 / x + Fraction(3, 16) / x**2, x).solution
    assert rational is not None and rational.case == 1 and rational.verify()
    assert quadratic is not None and quadratic.case == 2 and quadratic.verify()
    assert "x != 0" in quadratic.domain_conditions
    print("  Kovacic: y'' + 2y' = 0 (rational); y'' + (3/(16*x^2) - 1/x)*y = 0 (quadratic, x != 0)")

    airy = ode.solve_kovacic(0, -x, x)
    assert not airy.is_liouvillian
    print("  Airy y'' = x*y: Kovacic excludes all Liouvillian cases")

    rhs = 1 + (y - x) ** 2
    integral = ode.solve_first_order_lie(rhs, x, y, degree=0)
    h = integral.primitive
    assert h is not None and (h - x - 1 / (y - x)).cancel().is_zero()
    xi, eta = integral.symmetry.xi, integral.symmetry.eta
    print(f"  y' = 1 + (y - x)^2: (xi, eta) = ({xi}, {eta}); x + 1/(y - x) = C for y != x")
    assert rhs.subs({y: x}) == x.diff(x)
    print("    y = x also solves the ODE; division by (y - x)^2 excludes it from this family.")


def _certify_pdes() -> None:
    print("\n6. PDEs: Noether current and Hirota KdV two-soliton")
    jet = pde.JetSpace("x", "t", "u")
    u, ut, ux = jet.coordinate("u"), jet.coordinate("t"), jet.coordinate("x")
    lagrangian = (ut**2 - ux**2 - u**2) / 2
    current = pde.noether_conservation_law(jet, lagrangian, pde.LiePointSymmetry(0, 1, 0))
    divergence = jet.total_derivative(current.density, "t") + jet.total_derivative(
        current.flux, "x"
    )
    assert current.characteristic == -ut
    assert (divergence + current.characteristic * current.euler_lagrange).expand().is_zero()
    print(
        f"  Klein-Gordon time translation: density = {current.density.expand()}, flux = {current.flux} (off-shell identity verified)"
    )

    first = pde.ExponentialTerm(1, 1, -1)
    second = pde.ExponentialTerm(1, 2, -8)
    terms = pde.soliton_two("kdv", first, second)
    assert terms[-1].amplitude == Fraction(1, 9)
    assert pde.soliton_bilinear_residual("kdv", terms) == []
    tau = sum(term.to_expr("x", "t") for term in terms)
    print(f"  KdV tau = {tau}; (D_x D_t + D_x^4) tau·tau = 0")


def _compute_cryptographic_examples() -> None:
    print("\n7. Cryptography: LLL, AES, NTT, ECC isogeny, R1CS, and Reed-Solomon")
    red, unimod = LatticeBasis([[1, 0, 1000], [0, 1, 1001], [0, 0, 2003]]).lll()
    print(f"  First LLL-reduced vector: {red[0]} (unimodular rows={len(unimod)})")
    bits_11b = [(0x11B >> i) & 1 for i in range(9)]
    aes_field = FiniteExtField(2, bits_11b)
    inv_53 = aes_field.element([(0x53 >> i) & 1 for i in range(7)]).inverse()
    print(
        f"  AES F_{{2^8}} inverse(0x53) = 0x{sum(b << i for i, b in enumerate(inv_53.coefficients)):02X}"
    )
    ring = CyclotomicRing(4, 17)
    print(
        f"  Cyclotomic Z_17[x]/(x^4+1) NTT product: {ring.multiply_ntt([1, 2, 0, 1], [0, 1, 0, 0])}"
    )
    curve = PrimeCurve(13, 1, 0)
    gen = curve.point(0, 0)
    iso = curve.velu_isogeny([curve.identity(), gen])
    print(
        f"  ECC 2-isogeny over F_13: E{curve.coefficients} -> E'{iso.target.coefficients} (deg={iso.degree})"
    )
    r1cs_buggy = R1csSystem(7, 4, [([(1, 1)], [(1, 1)], [(2, 1)])])
    witnesses = r1cs_buggy.find_underconstrained_witnesses([(1, 3)])
    print(
        f"  ZK R1CS under-constrained detector found {len(witnesses)} distinct witnesses: {witnesses}"
    )
    rs = ReedSolomonCode(11, 3, [1, 2, 3, 4, 5, 6, 7])
    cw = rs.encode([2, 5, 1])
    corrupted = list(cw)
    corrupted[1] = (corrupted[1] + 4) % 11
    corrupted[5] = (corrupted[5] + 7) % 11
    corrected, errors = rs.decode(corrupted)
    assert corrected == cw
    print(
        f"  Reed-Solomon over F_11 recovered {len(errors)} errors {errors} -> codeword exact match={corrected == cw} (expr check: {E(1) + E(1)})"
    )


def _certify_lattice_optima() -> None:
    print("\n8. Lattices: exact shortest and closest vector certificates")
    basis = LatticeBasis([[4, 0], [1, 5]])
    svp = basis.exact_svp()
    assert svp.squared_norm == 16 and svp.verify(basis)
    shortest, coefficients = svp.point
    print(
        f"  SVP: {shortest} from row coefficients {coefficients}; squared norm = {svp.squared_norm}"
    )

    target = [Fraction(21, 4), Fraction(16, 3)]
    cvp = basis.exact_cvp(target)
    assert cvp.point == ([5, 5], [1, 1]) and cvp.squared_distance == Fraction(25, 144)
    assert cvp.verify(basis, target)
    closest, _ = cvp.point
    print(
        f"  CVP: {closest} nearest ({target[0]}, {target[1]}); squared distance = {cvp.squared_distance}"
    )


def _audit_witness_multiplicity() -> None:
    print("\n9. Toy constraint audits: PlonKish and AIR over F_7")
    prime, public = 7, [3]
    minus_one = prime - 1
    instance, advice, spare = ("instance", 0, 0), ("advice", 0, 0), ("advice", 1, 0)

    plonk = PlonkishCircuit(prime, 1, 2, instance_columns=1)
    plonk.add_gate(None, [(1, [(instance, 2)]), (minus_one, [(advice, 1)])])
    plonk_a, plonk_b = plonk.find_underconstrained_witnesses(public)
    assert plonk_a != plonk_b
    plonk.add_gate(None, [(1, [(spare, 1)])])
    (plonk_unique,) = plonk.find_underconstrained_witnesses(public)
    assert plonk_unique == [2, 0]
    print(
        f"  PlonKish: public square 3^2 = 2 leaves a free cell: {plonk_a}, {plonk_b}; pin it to 0 -> {plonk_unique}"
    )

    air = AirCircuit(prime, 3, 1, public_inputs=1)
    next_row = ("advice", 0, 1)
    air.add_transition([(1, [(next_row, 1)]), (minus_one, [(advice, 1)]), (minus_one, [])])
    air_a, air_b = air.find_underconstrained_witnesses(public)
    assert air_a != air_b
    air.add_boundary(0, [(1, [(advice, 1)]), (minus_one, [(instance, 1)])])
    (air_unique,) = air.find_underconstrained_witnesses(public)
    assert air_unique == [3, 4, 5]
    print(
        f"  AIR: next = current + 1 leaves the start free: {air_a}, {air_b}; set it to 3 -> {air_unique}"
    )


if __name__ == "__main__":
    main()
