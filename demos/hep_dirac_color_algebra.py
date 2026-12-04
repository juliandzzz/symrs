#!/usr/bin/env python3
"""Demo C: Long-chain d-dim Dirac traces, high-loop SU(Nc) color & multivariate Zp64 algebra.

Zero SymPy dependency. Showcases three classic FORM/FeynCalc/algebra bottlenecks in SymRS:
  1. Escalating d-dimensional Dirac gamma-matrix traces (up to 12 gammas) + full model-driven
     QCD gg -> gg and q qbar -> gg spin/color-summed tree amplitudes squared.
  2. Multi-loop SU(Nc) color contractions (adjoint f^{abc} topologies and 6-generator traces).
  3. Large 6-variable kinematic/Symanzik polynomial GCD and factorization via CompactPoly +
     Rayon Zp64 Zippel modular algorithms.
"""

from __future__ import annotations

import time

import symrs as sr
from symrs import S, Symbol, hep


def run_dirac_and_qcd_amplitudes_demo() -> None:
    print("=== 1. Long-Chain d-Dim Dirac Traces & Model-Driven QCD Tree Amplitudes ===")
    d = Symbol('d')
    # 1a. Escalating traces of 4, 6, 8, 10 slashed momenta in symbolic d dimensions
    momenta = [f'p{k}' for k in range(1, 13)]
    for n in (4, 6, 8, 10):
        chain = [('slash', momenta[k]) for k in range(n)]
        t0 = time.perf_counter()
        tr = hep.dirac_trace(chain).contract().scalar_value()
        dt = time.perf_counter() - t0
        n_terms = len(tr.operands()) if tr.kind() == 'add' else 1
        print(f"  Tr(p1/ ... p{n}/) in d-dim: {n_terms:>5,} scalar terms in {dt * 1000:7.2f} ms")

    # 1b. Contracted 12-gamma trace with 2 Lorentz contractions + 8 slashed momenta (in symbolic d)
    chain_12: list[tuple[str, str] | tuple[str, str, str]] = [
        ('gamma', 'mu', 'up'), ('slash', 'p1'), ('gamma', 'nu', 'up'), ('slash', 'p2'),
        ('gamma', 'rho', 'up'), ('slash', 'p3'), ('gamma', 'mu', 'down'), ('slash', 'p4'),
        ('gamma', 'nu', 'down'), ('slash', 'p1'), ('gamma', 'rho', 'down'), ('slash', 'p2'),
    ]
    t0 = time.perf_counter()
    tr12 = hep.dirac_trace(chain_12).contract().scalar_value()
    t_tr12 = time.perf_counter() - t0
    tr12_red = hep.Kinematics().reduce(tr12).expand()
    print(f"  Contracted 12-gamma trace (d-dim) -> Mandelstam reduction: {t_tr12 * 1000:.2f} ms")
    print(f"    d-dim reduced terms = {len(tr12_red.operands())}, at d=4: {str(tr12_red.subs({d: 4}).expand())[:90]}...")

    # 1c. Full model-driven QCD tree amplitudes: gg -> gg (4 diagrams) & q qbar -> gg (3 diagrams)
    qcd = hep.Model.qcd()
    s, t, u = S('s', 't', 'u')
    gs, nc, mq = S('g_s', 'Nc', 'm_q')
    for incoming, outgoing, label in (
        (['g', 'g'], ['g', 'g'], 'g g -> g g'),
        (['q', 'q~'], ['g', 'g'], 'q q~ -> g g'),
    ):
        proc = hep.Process(qcd, incoming, outgoing)
        t0 = time.perf_counter()
        diags = proc.generate_diagrams()
        amp2 = hep.tree_amplitude_squared(proc, dimension=4)
        dt = time.perf_counter() - t0
        val = amp2.subs({s: 10, t: -3, u: -7, gs: 1, nc: 3, mq: 0}).eval_f64({})
        print(
            f"  QCD {label:<13}: {len(diags)} diagrams -> exact |M|^2 in {dt * 1000:.2f} ms "
            f"(at s=10, t=-3, g_s=1: {val:.6f})"
        )


def run_color_algebra_demo() -> None:
    print("\n=== 2. High-Loop SU(Nc) Color Algebra & Casimir Contractions ===")
    nc = Symbol('Nc')
    cases = [
        ('2-loop Tr(T^a T^b T^a T^b)', hep.Color.trace(['a', 'b', 'a', 'b'])),
        (
            '3-loop non-planar Tr(T^a T^b T^c T^a T^b T^c)',
            hep.Color.trace(['a', 'b', 'c', 'a', 'b', 'c']),
        ),
        (
            '3-loop ladder Tr(T^a T^b T^c T^c T^b T^a)',
            hep.Color.trace(['a', 'b', 'c', 'c', 'b', 'a']),
        ),
        (
            '3-loop adjoint triangle f^{abe} f^{bcd} f^{cae} f^{edf}...',
            hep.Color.structure_constant('a', 'b', 'c')
            * hep.Color.structure_constant('a', 'd', 'e')
            * hep.Color.structure_constant('b', 'd', 'f')
            * hep.Color.structure_constant('c', 'e', 'f'),
        ),
        (
            '4-loop 8-generator Tr(T^a T^b T^c T^d T^a T^b T^c T^d)',
            hep.Color.trace(['a', 'b', 'c', 'd', 'a', 'b', 'c', 'd']),
        ),
    ]
    for label, expr in cases:
        t0 = time.perf_counter()
        reduced = expr.contract().scalar_value()
        dt = time.perf_counter() - t0
        at_3 = reduced.subs({nc: 3})
        print(f"  {label:<56} ({dt * 1000:6.2f} ms)")
        print(f"    SU(Nc) = {reduced}  |  SU(3) = {at_3}")


def run_multivariate_kinematic_algebra_demo() -> None:
    print("\n=== 3. Large 6-Variable Symanzik/Kinematic Polynomial GCD & Factorization ===")
    s, t, m2, mh2 = S('s', 't', 'm2', 'mh2')
    # Build exact 6-variable massive 2-loop double-box Symanzik polynomials U and F (at x7 = 1)
    g_db = hep.FeynmanGraph.from_edges(
        6,
        [(0, 1, m2), (1, 2, m2), (2, 3, m2), (3, 4, m2), (4, 5, m2), (5, 0, m2), (1, 4, m2)],
        [(0, 'p1', 0), (5, 'p2', 0), (2, 'p3', mh2), (3, 'p4', mh2)],
        {
            ('p1', 'p2'): s, ('p3', 'p4'): s,
            ('p1', 'p3'): t, ('p2', 'p4'): t,
            ('p1', 'p4'): 2 * mh2 - s - t, ('p2', 'p3'): 2 * mh2 - s - t,
        },
    )
    sym = g_db.symanzik()
    params = list(sym.parameters)
    kin = {s: 5, t: -2, mh2: sr.rational(1, 2), m2: 1, params[-1]: 1}
    u6 = sym.u.subs(kin).expand()
    f6 = sym.f.subs(kin).expand()
    x1, x2, x3, x4, x5, x6 = params[:-1]

    # Construct two large 6-variable polynomials sharing G = f6 * u6 (degree 5 in 6 vars)
    # multiplied by distinct 6-variable quadratic cofactors A and B
    cofactor_a = (2 * x1**2 - 3 * x2 * x3 + x4 * x5 - 5 * x6 + 7).expand()
    cofactor_b = (x1 * x6 + 4 * x2**2 - x3 * x4 + 3 * x5**2 - 11).expand()
    common = sr.polynomial((f6 * u6).expand())
    t0 = time.perf_counter()
    poly_p = sr.polynomial((f6 * u6 * cofactor_a).expand())
    poly_q = sr.polynomial((f6 * u6 * cofactor_b).expand())
    t_mul = time.perf_counter() - t0
    print(
        f"  Built 6-var degree-7 products in {t_mul * 1000:.2f} ms: "
        f"P has {len(poly_p.to_expr().operands()):,} terms, Q has {len(poly_q.to_expr().operands()):,} terms"
    )

    t0 = time.perf_counter()
    g_recovered = poly_p.gcd(poly_q)
    t_gcd = time.perf_counter() - t0
    assert g_recovered.gcd(common) == g_recovered
    print(
        f"  CompactPoly + Rayon Zp64 Zippel 6-var GCD(P, Q): {t_gcd * 1000:.2f} ms "
        f"(recovered {len(g_recovered.to_expr().operands())} terms)"
    )

    # Multivariate factorization of a 6-variable product U6 * lin * (U6 + shift)
    lin = x1 + 2 * x2 - 3 * x3 + 5 * x4 - x5 + 7 * x6 + 1
    prod = (u6 * lin * (u6 + 3 * x1 - 2 * x6 + 1)).expand()
    t0 = time.perf_counter()
    factored = prod.factor()
    t_fac = time.perf_counter() - t0
    assert (factored.expand() - prod).expand() == 0
    print(
        f"  Multivariate 6-var factorization ({len(prod.operands()):,} expanded terms): "
        f"{t_fac * 1000:.2f} ms (exact product verified)"
    )


def main() -> None:
    run_dirac_and_qcd_amplitudes_demo()
    run_color_algebra_demo()
    run_multivariate_kinematic_algebra_demo()


if __name__ == '__main__':
    main()
