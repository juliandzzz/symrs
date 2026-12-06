#!/usr/bin/env python3
"""Demo B: Multiscale 2-loop IBP (Zp64 Rayon), 256-bit AMFlow/DiffExp & HyperInt.

Zero SymPy dependency. Showcases three core loop-integral pipelines in symrs.hep:
  1. Multiscale Laporta IBP reduction (Zp64 finite-field reconstruction) + IbpReductionCache
     symmetry sharing on 2-loop massive kite and 1-loop massless box.
  2. AuxiliaryMassFlow (AMFlow) vacuum seeding + 256-bit multiprecision DiffExp transport
     verified to >60 decimal digits against the closed-form analytic result, plus
     two-scale MultiParameterDifferentialEquation integrability & Pfaffian path transport.
  3. HyperInt compatibility-graph linear reducibility, moving-letter fibration basis,
     exact 2-loop kite period, and parallel Rayon hyperlogarithm evaluation.
"""

from __future__ import annotations

import tempfile
import time
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path

from symrs import S, hep


def run_ibp_and_cache_demo() -> None:
    print("=== 1. Multiscale 2-Loop Laporta IBP (Zp64 Rayon) & IbpReductionCache ===")
    s, t = S('s', 't')

    # 1a. 2-loop massive kite (5 propagators) — exact Q(d) reconstruction at rational kinematics
    kite = hep.IntegralFamily.massive_kite(Fraction(7, 5), Fraction(2, 3))
    targets = [(1, 1, 1, 1, 1), (2, 1, 1, 1, 1), (1, 2, 1, 1, 1), (1, 1, 2, 1, 1)]
    cache = hep.IbpReductionCache()

    t0 = time.perf_counter()
    cold = cache.reduce_with_cache(kite, targets, bounds=(1, 0), modular=True, primes=2)
    t_cold = time.perf_counter() - t0
    print(
        f"  2-loop massive kite (cold Zp64 Laporta, {len(targets)} targets): "
        f"{t_cold * 1000:.2f} ms | masters = {cold['masters']} | stats = {cold['stats']}"
    )
    for target in targets[1:3]:
        print(f"    I{target} -> {cold['solutions'][target]}")

    with tempfile.TemporaryDirectory() as tmpdir:
        cache_path = Path(tmpdir) / 'kite.ibp'
        cache.save(cache_path)
        reloaded = hep.IbpReductionCache.load(cache_path)
        t0 = time.perf_counter()
        warm = reloaded.reduce_with_cache(kite, targets, bounds=(1, 0), modular=True, primes=2)
        t_warm = time.perf_counter() - t0
        assert warm['solutions'] == cold['solutions']
        print(
            f"  Reloaded binary cache ({cache_path.stat().st_size:,} B, warm hit): "
            f"{t_warm * 1000:.3f} ms ({t_cold / max(t_warm, 1e-9):.1f}x faster) | stats = {warm['stats']}"
        )

    # 1b. 1-loop massless box — bivariate exact Q(d, t/s) modular reconstruction
    box = hep.IntegralFamily.massless_box(s, t)
    t0 = time.perf_counter()
    box_red = box.reduce([(2, 1, 1, 1), (1, 2, 1, 1)], r_max=1, s_max=0, modular=True)
    t_box = time.perf_counter() - t0
    print(f"  1-loop massless box exact symbolic Q(d, s, t) reduction: {t_box * 1000:.2f} ms")
    print(f"    I(2,1,1,1) = {box_red[(2, 1, 1, 1)]}")


def run_amflow_and_256bit_diffexp_demo() -> None:
    print("\n=== 2. 256-Bit Multiprecision DiffExp, AMFlow Seeding & Two-Scale Pfaffian DE ===")
    rho, mass, eps, eta = S('rho', 'mass_squared', 'eps', 'eta')

    # 2a. AMFlow vacuum seeding -> physical boundary -> f64 DiffExp kinematic transport
    family = hep.IntegralFamily.equal_mass_bubble(1, -rho)
    t0 = time.perf_counter()
    system = hep.DifferentialEquationSystem.from_family(
        family, [[1, 0], [1, 1]], rho, eps, r_max=2, s_max=1
    )
    t_de = time.perf_counter() - t0
    print(
        f"  Equal-mass bubble DE built from IBP in {t_de * 1000:.2f} ms | "
        f"dim={system.dimension}, singular poles={system.singular_poles()}"
    )

    aux = hep.AuxiliaryMassFlow.equal_mass_bubble(
        Fraction(1, 2), 1, eta, eps, r_max=2, s_max=1
    )
    opts_f64 = hep.EvaluationOptions(epsilon_order=2)
    t0 = time.perf_counter()
    asymptotic = hep.equal_mass_bubble_seed(0.5, 1.0, 8j, opts_f64.epsilon_order)
    phys_seed, _ = aux.physical_boundary(asymptotic, 0.5, opts_f64)
    ev_f64 = hep.IntegralEvaluator(system, opts_f64)
    vals_f64, _ = ev_f64.evaluate(phys_seed, 5.0)
    t_amf = time.perf_counter() - t0
    print(f"  AMFlow vacuum seed (eta=8i -> 0) + DiffExp (rho=0.5 -> 5.0): {t_amf * 1000:.1f} ms")
    print(
        f"    Bubble(rho=5): eps^-1 = {vals_f64[1].coefficient(-1).real:.12f}, "
        f"eps^0 = {vals_f64[1].coefficient(0).real:.12f}, "
        f"eps^1 = {vals_f64[1].coefficient(1).real:.12f}"
    )

    # 2b. 256-bit multiprecision DiffExp transport verified to >60 decimal digits!
    gamma_str = (
        '0.5772156649015328606065120900824024310421593359399235988057672348848677244317224'
    )
    with localcontext() as ctx:
        ctx.prec = 95
        gamma = Decimal(gamma_str)

        def bubble_finite_exact(r_val: Decimal) -> Decimal:
            root = (r_val / (r_val + 4)).sqrt()
            return 2 - gamma - ((1 + root) / (1 - root)).ln() / root

        opts_mp = hep.EvaluationOptions(series_order=140, epsilon_order=0, threads=1)
        ev_mp = hep.MpIntegralEvaluator(system, precision_bits=256, options=opts_mp)
        seed_mp = hep.MpBoundarySeed(
            '2',
            [
                hep.MpLaurentSeries(-1, ['1', str(1 - gamma)], precision_bits=256),
                hep.MpLaurentSeries(
                    -1, ['1', str(bubble_finite_exact(Decimal(2)))], precision_bits=256
                ),
            ],
            precision_bits=256,
        )
        t0 = time.perf_counter()
        vals_mp, _ = ev_mp.evaluate(seed_mp, '5')
        t_mp = time.perf_counter() - t0
        re_str, im_str = vals_mp[1].coefficient(0)
        exact_5 = bubble_finite_exact(Decimal(5))
        abs_err = abs(Decimal(re_str) - exact_5)
        print(f"  256-bit multiprecision DiffExp (rho=2 -> 5, order=140): {t_mp * 1000:.1f} ms")
        print(f"    Transported (65d): {re_str[:68]}")
        print(f"    Analytic    (65d): {str(exact_5)[:68]}")
        print(f"    Absolute error   : {abs_err:.3e}  (Im = {Decimal(im_str):.3e})")

    # 2c. Two-scale MultiParameterDifferentialEquation with integrability verification
    two_scale_fam = hep.IntegralFamily.equal_mass_bubble(mass, -rho)
    mp_cache = hep.IbpReductionCache()
    t0 = time.perf_counter()
    pfaff = hep.MultiParameterDifferentialEquation.from_family(
        two_scale_fam, [[1, 0], [1, 1]], [rho, mass], eps, r_max=2, s_max=1, cache=mp_cache
    )
    pfaff.verify_integrability()
    t_pfaff = time.perf_counter() - t0
    print(
        f"  Two-scale Pfaffian DE (dA_rho/dm - dA_m/drho + [A_rho, A_m] == 0): "
        f"{t_pfaff * 1000:.2f} ms | params = {pfaff.parameters}"
    )


def run_hyperint_and_periods_demo() -> None:
    print("\n=== 3. HyperInt Linear Reducibility, Fibration Basis & 2-Loop Kite Period ===")
    x, y, z = S('x', 'y', 'z')

    # 3a. Compatibility-graph linear reducibility & automatic parametric integration
    integrand = z * (x * z + (y + z) * (y + 2 * z)) ** -2
    t0 = time.perf_counter()
    order_rep = hep.find_linear_integration_order([x + (y + 1) * (y + 2)], [y, x])
    assert order_rep["reducible"]
    exact_val = hep.integrate_parametric_auto(integrand, [y, x, z])
    t_hyp = time.perf_counter() - t0
    print(
        f"  Linear-reducibility Fubini order: {order_rep['order']} "
        f"-> auto parametric integral = {exact_val} ({t_hyp * 1000:.2f} ms)"
    )

    # 3b. Moving-letter fibration basis transformation
    fib_terms = hep.change_fibration_basis(hep.HyperlogWord([-1 - x]), x, x)
    print(f"  Fibration basis G(-1-x; x) -> {len(fib_terms)} fixed-letter hyperlog terms")

    # 3c. Exact 2-loop kite period (massless -> 6*zeta(3)) + parallel Rayon hyperlog quadrature
    t0 = time.perf_counter()
    p_massless = hep.kite_period(1, 0, 0)
    p_massive = hep.kite_period(1, 1, 2)
    t_kite = time.perf_counter() - t0
    zeta3 = hep.zeta_real(3)
    print(f"  2-loop massless kite period (exact symbolic) = {p_massless}  |  6*zeta(3) = {6 * zeta3:.14f}")
    print(f"  2-loop two-mass kite period (m1^2=1, m2^2=2) = {str(p_massive)[:90]}... ({t_kite * 1000:.1f} ms)")

    weights = [0, 1, 0, 1]  # weight-4 Goncharov polylogarithm G(0,1,0,1; z)
    pts = [0.05 + 0.85 * i / 1023 for i in range(1024)]
    t0 = time.perf_counter()
    vals = hep.evaluate_hyperlog_points_parallel(weights, pts)
    t_par = time.perf_counter() - t0
    print(
        f"  Parallel Rayon weight-4 G(0,1,0,1; z) at {len(pts)} points: "
        f"{t_par * 1000:.2f} ms (sample G(0,1,0,1; 0.5) = {vals[len(vals)//2]:.12f})"
    )


def main() -> None:
    run_ibp_and_cache_demo()
    run_amflow_and_256bit_diffexp_demo()
    run_hyperint_and_periods_demo()


if __name__ == '__main__':
    main()
