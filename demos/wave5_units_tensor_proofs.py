"""SymRS Wave 5 showcase: dimensional analysis, symbolic tensor AD, proof replay & algebra."""

from __future__ import annotations

import math
from fractions import Fraction

import symrs as sr
from symrs import E, Q, S, interop, ml, ntheory, pi, sqrt, symbols, tensor_ir, units, verify


def main() -> None:
    _dimensional_analysis()
    _symbolic_tensor_ir_and_ml()
    _proof_certificates_and_lean4()
    _algebraic_presentation_and_integrals()
    _ecm_factoring_and_timeout()


def _dimensional_analysis() -> None:
    print("=== 1. Dimensional analysis, Buckingham Pi & natural-unit restoration ===")
    rho, v, diam, mu = symbols("rho v D mu")
    (reynolds,) = units.buckingham_pi(
        [
            (rho, units.MASS / units.LENGTH**3),
            (v, units.SPEED),
            (diam, units.LENGTH),
            (mu, units.VISCOSITY),
        ]
    )
    assert reynolds.exponents == [1, 1, 1, -1]
    print(f"  Buckingham Pi (pipe flow): Re = {reynolds.expression.without_conditions()}")

    m_bh, gravity, c_light, hbar, k_b = symbols("M G c hbar k_B")
    constants = ["hbar", "c", "G", "k_B"]
    env = units.DimensionEnv({"M": units.MASS})
    r_s = units.restore_natural_units(2 * m_bh, units.LENGTH, env, constants)
    t_h = units.restore_natural_units(1 / (8 * pi * m_bh), units.TEMPERATURE, env, constants)
    assert r_s.without_conditions().equals((2 * gravity * m_bh / c_light**2).without_conditions())
    assert t_h.without_conditions().equals(
        (hbar * c_light**3 / (8 * pi * gravity * k_b * m_bh)).without_conditions()
    )
    c_val = units.codata("c")
    assert c_val is not None and c_val.si_value == 299792458
    print(f"  Schwarzschild radius: r_s = {r_s.without_conditions()}")
    print(f"  Hawking temperature : T_H = {t_h.without_conditions()}")


def _symbolic_tensor_ir_and_ml() -> None:
    print("\n=== 2. Symbolic-shape Tensor IR, exact matrix AD & ML objectives ===")
    x_mat = tensor_ir.TensorExpr.variable("X", [2, 2])
    env = tensor_ir.TensorBindings()
    env.bind(x_mat, [4, 2, 2, 10])
    chol = env.evaluate(x_mat.cholesky())
    grad_logdet = env.evaluate(x_mat.logdet().gradient(x_mat))
    inv_t = env.evaluate(x_mat.inverse().transpose())
    assert chol == [2, 0, 1, 3]
    assert grad_logdet == inv_t
    print(f"  Exact Cholesky([[4,2],[2,10]]) = {chol}; d/dX logdet(X) == X^-T verified")

    n = tensor_ir.DimExpr.named("n")
    logits = tensor_ir.TensorExpr.variable("Z", [n, 3])
    targets = tensor_ir.TensorExpr.variable("Y", [n, 3])
    loss = ml.categorical_cross_entropy(logits, targets, 1)
    assert loss.axes == []
    print(f"  ML categorical cross-entropy shape={loss.axes} over symbolic batch dim {n}")


def _proof_certificates_and_lean4() -> None:
    print("\n=== 3. Positivstellensatz certificates, replay & Lean 4 / Coq / Isabelle export ===")
    target = "1 - x^2 - y^2 + x*y"
    ineqs = ["1 - x^2 - y^2"]
    eqs = ["y"]
    putinar = verify.putinar_certificate(target, ineqs, eqs, max_degree=2)
    assert putinar is not None
    cert = verify.ProofCertificate.from_putinar(target, ineqs, eqs, putinar)
    audit = verify.verify_certificate(cert)
    assert audit.statistics == {"inequalities": 1, "equalities": 1}
    lean = interop.export_proof_lean4(cert)
    coq = verify.export_coq(cert)
    isabelle = verify.export_isabelle(cert)
    assert lean == verify.export_lean4(cert)
    assert lean.startswith("import Mathlib") and "theorem symrs_certificate" in lean
    assert coq.startswith("From Coq Require Import")
    assert isabelle.startswith("theory Symrs_Certificate")
    print(
        f"  Putinar proof replayed ({audit.statistics}); exported Lean 4 ({len(lean)} B), "
        f"Coq ({len(coq)} B), Isabelle ({len(isabelle)} B)",
    )


def _algebraic_presentation_and_integrals() -> None:
    print("\n=== 4. Gauss trig, radsimp, 3-level sqrtdenest, minpoly & guided integrals ===")
    cos17 = sr.simplify(sr.cos(pi / 17))
    assert "cos(" not in str(cos17)
    assert math.isclose(float(cos17), math.cos(math.pi / 17), abs_tol=1e-14)
    print(f"  cos(pi/17) exact radical verified to 1e-14 ({len(str(cos17))} chars)")

    a, b, x, u, r = symbols("a b x u r")
    c = b ** Q(1, 3)
    rat = sr.radsimp(a / (x + c))
    assert sr.denom(rat).without_conditions().equals(x**3 + b)
    root2 = sqrt(2)
    denested = sr.sqrtdenest(sqrt(4 + root2 + 2 * sqrt(4 + 2 * root2)))
    assert denested.without_conditions() == (sqrt(2 + root2) + root2).without_conditions()
    mp = sr.minimal_polynomial(sqrt(a) + sqrt(b), x)
    assert mp.expand() == (x**4 - 2 * (a + b) * x**2 + (a - b) ** 2).expand()
    print(f"  radsimp denom: {sr.denom(rat).without_conditions()} | sqrtdenest: {denested.without_conditions()}")
    print(f"  minimal_polynomial(sqrt(a) + sqrt(b), x) = {mp}")

    ibp = sr.integrate_by_parts(x, sr.exp(x), x)
    sub = sr.substitute_integral(2 * x * sr.cos(x**2), x, x**2, u)
    semi = sr.integrate(sqrt(r**2 - x**2), (x, -r, r))
    assert sr.diff(ibp, x).equals(x * sr.exp(x))
    assert sr.diff(sub, x).equals(2 * x * sr.cos(x**2))
    assert semi == pi * r * E("abs(r)") / 2
    print(f"  Guided integrals verified; int_-r^r sqrt(r^2-x^2) dx = {semi}")


def _ecm_factoring_and_timeout() -> None:
    print("\n=== 5. ECM/Pollard p-1 integer factoring, Q() & cooperative timeout ===")
    semiprime = 1000000007 * 1000000009 * 1000000021
    factors = ntheory.factor_int(semiprime)
    assert factors == {1000000007: 1, 1000000009: 1, 1000000021: 1}
    with sr.timeout(5.0):
        expanded = ((S('x') + S('y') + Q(1, 3)) ** 10).expand()
    assert len(expanded.operands()) == 66 and Q(1, 3).as_rational() == Fraction(1, 3)
    print(f"  factor_int({semiprime}) = {factors}; timeout-guarded expansion = {len(expanded.operands())} terms")


if __name__ == "__main__":
    main()
