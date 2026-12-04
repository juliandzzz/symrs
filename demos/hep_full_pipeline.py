#!/usr/bin/env python3
"""Run small exact and numerical HEP checks without SymPy.

From the repository root, run: uv run python demos/hep_full_pipeline.py
"""

from fractions import Fraction
from functools import reduce
from itertools import product
from math import isclose, log, pi
from operator import mul
from time import perf_counter

from symrs import Float, S, Symbol, hep


def chiral_and_color_algebra():
    p, q = hep.Momentum("p1"), hep.Momentum("p2")
    va = hep.dirac_trace([p, "mu", "proj_l", q, "nu", "proj_l"], scheme="four_dim")
    contracted = (va * hep.Tensor.metric("mu", "nu", "down")).contract()
    assert contracted.scalar_value() == -4 * p.dot(q)
    print(f"V-A trace: {va}")

    eps = Symbol("eps")
    free = ["mu", "nu", "rho", "sigma"]
    axial = [("gamma", "a", "up"), "gamma5", ("gamma", "a", "down"), *free]
    larin = hep.dirac_trace_with_scheme(axial, "larin", 4 - 2 * eps)
    bmhv = hep.dirac_trace_with_scheme(axial, "bmhv", 4 - 2 * eps)
    base = hep.dirac_trace_with_scheme(["gamma5", *free], "bmhv", 4 - 2 * eps)
    difference = (bmhv.to_expr() - larin.to_expr()).expand()
    assert difference == (-2 * eps * base.to_expr()).expand()
    print(f"BMHV - Larin at d=4-2ε: {difference}")

    pair = hep.Color.generator("a", "i", "j") * hep.Color.generator("a", "j", "i")
    for name, group in [("SO(6)", hep.GaugeGroup.so(6)), ("Sp(4)", hep.GaugeGroup.sp(4))]:
        contraction = pair.contract_with_group(group).scalar_value()
        assert contraction == group.dim_adj() * group.t_f()
        print(f"{name} closed generator pair: {contraction}")


def multipoint_tensor_reduction():
    point = hep.MultiPointKinematics([2, 0, 0, 0, 0])
    assert point.check_gram_4d({}) == "satisfied"
    print(f"Five-point invariants: {[str(invariant) for _, invariant in point.basis()]}")

    p = point.momenta[0]
    k, q = hep.Momentum("k"), hep.Momentum("q")
    labels = [f"m{i}" for i in range(5)]
    rank_five = reduce(mul, (hep.Tensor.momentum(k, label) for label in labels))
    reducer = hep.TensorReducer(4, [k]).with_external_gram([p], point.gram_matrix([0]))
    projected = reducer.reduce(rank_five)
    probe = reduce(mul, (hep.Tensor.momentum(p, label, "down") for label in labels))
    scalar = (projected * probe).contract().scalar_value().replace(p.dot(p), 2)
    assert (scalar - k.dot(p) ** 5).expand().is_zero()

    mixed = hep.Tensor.momentum(k, "mu") * hep.Tensor.momentum(q, "nu")
    projected_mixed = hep.TensorReducer(4, [k, q]).reduce(mixed)
    contraction = (projected_mixed * hep.Tensor.metric("mu", "nu", "down")).contract()
    assert contraction.scalar_value() == k.dot(q)
    print(f"Rank-five longitudinal contraction checked; two-loop moment: {projected_mixed}")


def tree_gluon_amplitudes():
    prime = 1_000_000_007
    five = hep.SpinorKinematics.generate_modular(prime, 5, seed=12345)
    order = list(range(5))
    mhv = hep.gluon_amplitude(five, order, [-1, -1, 1, 1, 1])
    assert mhv == five.evaluate_parke_taylor_reduced(hep.parke_taylor(order, [0, 1]))
    assert mhv != 0

    six = hep.SpinorKinematics.generate_modular(prime, 6, seed=12345)
    order = list(range(6))
    helicities = [-1, -1, -1, 1, 1, 1]
    nmhv = hep.gluon_amplitude(six, order, helicities)
    assert nmhv != 0
    assert nmhv == hep.gluon_amplitude(six, order[1:] + order[:1], helicities)
    print(f"Berends-Giele (mod {prime}): 5-gluon MHV={mhv}, 6-gluon NMHV={nmhv}")

    four = hep.SpinorKinematics.from_spinors_complex(
        [
            ([1, 0], [-1, 0]),
            ([0, 1], [0, -1]),
            ([0.6, 0.8], [0.6, 0.8]),
            ([-0.8, 0.6], [-0.8, 0.6]),
        ]
    )
    ddm = hep.DdmColorMetric(4, hep.GaugeGroup.su(3))
    ddm_sum = sum(ddm.gluon_squared(four, h) for h in product((-1, 1), repeat=4))
    process = hep.Process(hep.Model.qcd(), ["g", "g"], ["g", "g"])
    summed = hep.tree_amplitude_squared(process, dimension=4)
    sample = {"s": 1, "t": Fraction(-16, 25), "u": Fraction(-9, 25), "Nc": 3, "g_s": 1}
    expected = summed.subs(sample).to_float()
    assert isinstance(expected, Float)
    assert isclose(ddm_sum, float(expected), rel_tol=1e-12)
    print(f"gg → gg: DDM and model-based spin/color sums agree ({ddm_sum:.8g} at g_s=1)")


def ibp_reduction():
    s, m1_sq, m2_sq = S("s", "m1_sq", "m2_sq")
    bubble = hep.FeynmanGraph.from_edges(
        2, [(0, 1, m1_sq), (0, 1, m2_sq)], [(0, "p1", s), (1, "p2", s)]
    )
    family = bubble.to_ibp_family(bubble.external_gram())
    assert family is not None
    target = (2, 1)
    sparse = family.reduce_result([target], bounds=(1, 0), modular=True, primes=2, threads=2)
    exact = family.reduce_result([target], bounds=(1, 0), modular=False)
    assert sparse.solutions == exact.solutions
    symbols = {
        str(symbol)
        for coeff in sparse.solutions[target].values()
        for symbol in coeff.free_symbols()
    }
    assert symbols == {"d", "s", "m1_sq", "m2_sq"}
    print(f"Four-variable IBP: {len(sparse.masters)} masters; sparse and exact solves agree")

    symmetric = hep.IntegralFamily.equal_mass_bubble(m1_sq, s)
    generators = symmetric.discover_symmetries()
    assert [1, 0] in generators
    tangent = hep.SyzygyIbpGenerator(symmetric, protected_mask=0b11, max_degree=2)
    rows = tangent.identities((1, 1))
    assert rows and all(max(powers) <= 1 for row in rows for powers in row)
    print(f"Equal-mass line symmetries: {generators}; {len(rows)} no-raising IBP rows")


def box_geometry_and_sectors():
    s, t = S("s", "t")
    box = hep.FeynmanGraph.massless_box(s, t)
    polys = box.symanzik()
    point = {"s": -1, "t": -2}
    top_mask = 0b1111
    baikov = hep.BaikovRepresentation.from_graph(box, box.external_gram([s, t]))
    assert baikov is not None
    cut = baikov.maximal_cut(top_mask)
    cut_count = hep.CriticalPointSystem.from_baikov(cut, point).count()
    top_count = hep.CriticalPointSystem.from_lee_pomeransky(polys, top_mask, point).count()
    family_count = hep.count_lee_pomeransky_masters(polys, point)
    assert (cut_count, top_count, family_count) == (1, 1, 3)
    print(
        f"Box masters: Baikov cut={cut_count}, Lee-Pomeransky top={top_count}, family={family_count}"
    )

    loci = hep.landau_singularities(polys)
    assert any(locus.kind == "second_type" and locus.locus_polynomials == [s + t] for locus in loci)
    print("Box Landau loci include the second-type Gram equation s + t = 0")

    # The e^(gamma_E ε)-normalized box at s=-1, t=-2 in D=4-2ε.
    decomposition = hep.SectorDecomposition.from_symanzik(polys, [1] * 4)
    coefficients = decomposition.laurent(0).evaluate(point, quadrature_order=32)
    expected = {-2: 2, -1: -log(2), 0: -2 * pi**2 / 3}
    assert all(isclose(coefficients[k], value, rel_tol=2e-5) for k, value in expected.items())
    print(
        "Box Laurent coefficients:", ", ".join(f"ε^{k}: {v:.10g}" for k, v in coefficients.items())
    )


def canonical_flow_and_symbols():
    x, y, eps = S("x", "y", "eps")
    # The off-diagonal double pole is removable by a rational gauge.
    matrix = [[eps / x, 1 / x**2 + eps / x], [0, eps / x]]
    system = hep.DifferentialEquationSystem.from_matrix(x, eps, matrix)
    canonical = system.canonicalize()
    assert canonical.dlog_letters() == [x]
    expansion = canonical.expand_hyperlogs(1, [[0, 1]], 2)
    weight_two = expansion[2][0]
    print(
        f"Canonical dlog alphabet: {canonical.dlog_letters()}; ε² J₀ = {weight_two.to_expr(x - 1)}"
    )
    assert isclose(weight_two.evaluate_real(1), log(2) ** 2, rel_tol=1e-12)

    # Abel's five dilogarithms plus their logarithmic product term.
    u, v = (1 - x) / (1 - x * y), (1 - y) / (1 - x * y)
    uv = hep.SymbolExpr.from_tensor([u]).shuffle(hep.SymbolExpr.from_tensor([v]))
    terms = [(word, -coeff) for word, coeff in uv.terms()]
    for argument, sign in [(x, 1), (y, 1), (x * y, -1), (x * v, -1), (y * u, -1)]:
        terms.extend(
            (word, sign * coeff)
            for word, coeff in hep.classical_polylog_symbol(2, argument).terms()
        )
    assert hep.SymbolExpr(terms).is_zero()
    print("Abel five-term relation: Goncharov symbol vanishes")


def qed_cross_section():
    # UFO files are parsed as data; no Python modules are imported from the model.
    files = {
        "parameters.py": """
ZERO = Parameter(name='ZERO', nature='internal', type='real', value='0')
ee = Parameter(name='ee', nature='external', type='real', value=1.0)
""",
        "particles.py": """
import parameters as Param
a = Particle(pdg_code=22, name='a', antiname='a', spin=3, color=1, mass=Param.ZERO, width=Param.ZERO)
em = Particle(pdg_code=11, name='e-', antiname='e+', spin=2, color=1, mass=Param.ZERO, width=Param.ZERO)
mm = Particle(pdg_code=13, name='mu-', antiname='mu+', spin=2, color=1, mass=Param.ZERO, width=Param.ZERO)
ep = em.anti()
mp = mm.anti()
""",
        "couplings.py": "GC = Coupling(name='GC', value='-(ee*complex(0,1))', order={'QED':1})",
        "lorentz.py": "FFV = Lorentz(name='FFV', spins=[2,2,3], structure='Gamma(3,2,1)')",
        "vertices.py": """
from . import particles as P
from . import couplings as C
from . import lorentz as L
V1 = Vertex(name='V1', particles=[P.ep,P.em,P.a], color=['1'], lorentz=[L.FFV], couplings={(0,0):C.GC})
V2 = Vertex(name='V2', particles=[P.mp,P.mm,P.a], color=['1'], lorentz=[L.FFV], couplings={(0,0):C.GC})
""",
    }
    ufo = hep.Model.from_ufo_sources("massless_qed", files)
    assert not ufo.unsupported_vertices()
    process = hep.Process(ufo.model, ["e-", "e+"], ["mu-", "mu+"])
    assert len(process.generate_diagrams()) == 1
    averaged = hep.tree_amplitude_squared(process, dimension=4) / 4
    s, t, u, ee = S("s", "t", "u", "ee")
    expected_amplitude = 2 * ee**4 * (t**2 + u**2) / s**2
    assert (averaged - expected_amplitude).subs({"u": -s - t}).together().is_zero()

    energy, alpha = 10.0, 1 / 137

    def matrix_element(point):
        cos_theta = 2 * point.momenta[0].spatial[2] / energy
        # The checked massless expression with t,u = -s(1 ∓ cosθ)/2.
        return (4 * pi * alpha) ** 2 * (1 + cos_theta**2)

    result = hep.integrate_cross_section(
        hep.Rambo(energy, [0, 0]), matrix_element, samples=4096, seed=42
    )
    expected = 4 * pi * alpha**2 / (3 * energy**2)
    assert abs(result.value - expected) < 3 * result.standard_error
    print(
        f"UFO + RAMBO: sigma(e⁺e⁻ → μ⁺μ⁻) = {result.value:.6g} ± {result.standard_error:.2g} GeV⁻²"
    )
    print(f"Analytic massless QED result: {expected:.6g} GeV⁻²")


def main():
    start = perf_counter()
    chiral_and_color_algebra()
    multipoint_tensor_reduction()
    tree_gluon_amplitudes()
    ibp_reduction()
    box_geometry_and_sectors()
    canonical_flow_and_symbols()
    qed_cross_section()
    print(f"All checks passed in {perf_counter() - start:.2f} s")


if __name__ == "__main__":
    main()
