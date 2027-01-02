"""Cross-matrix M x N orthogonality tests locking ARCHITECTURE.md Matrices A-E."""

from __future__ import annotations

from fractions import Fraction

import pytest
import sympy
import symrs as sr
from symrs import E, Float, I, Matrix, Q, S, func, pi, sqrt, symbols
from symrs.algebra import cancel, groebner, together
from symrs.commutative import PolynomialIdeal
from symrs.ntheory import macaulay_resultant
from symrs.numerics import ComplexBall, RealBall, evaluate_ball, evaluate_complex_ball
from symrs.solvers import solve_real_system
from symrs.sympy_bridge import from_sympy, to_sympy


class TestMatrixALinearAlgebra:
    """Matrix A: Linear Algebra ops x {Q, Q(t), Q(alpha), rectangular M x N}."""

    def test_algebraic_decompositions_lu_qr_cholesky(self) -> None:
        s2 = sqrt(2)
        s3 = sqrt(3)
        # LU over Q(sqrt(2), sqrt(3))
        a = Matrix([[s2, 1], [1, s3]])
        lower, upper, perm = a.lu()
        pa = Matrix([a.row(i).to_list()[0] for i in perm])
        diff_lu = (lower @ upper - pa).expand().simplify()
        assert diff_lu.is_zero()

        # QR over Q(sqrt(2))
        b = Matrix([[s2, 1], [1, s2]])
        q_mat, r_mat = b.qr()
        assert (q_mat @ r_mat - b).simplify().is_zero()
        assert (q_mat.transpose() @ q_mat - Matrix.identity(2)).simplify().is_zero()

        # Cholesky over Q(sqrt(2)) on SPD matrix
        spd = Matrix([[3, s2], [s2, 3]])
        chol = spd.cholesky()
        assert (chol @ chol.transpose() - spd).simplify().is_zero()

    def test_algebraic_eigenvalues_eigenvectors_and_jordan(self) -> None:
        s2 = sqrt(2)
        m = Matrix([[s2, 1], [1, s2]])
        eigs = m.eigenvalues()
        assert sum(eigs.values()) == 2
        vects = m.eigenvects()
        assert len(vects) == 2
        for val, mult, basis in vects:
            assert mult == 1
            assert len(basis) == 1
            vec = basis[0]
            assert (m @ vec - vec * val).simplify().is_zero()

        p_mat, j_mat = m.jordan_form()
        assert (p_mat @ j_mat - m @ p_mat).simplify().is_zero()

    def test_rectangular_rational_rank_rref_nullspace_solve(self) -> None:
        # 6 x 8 moderate-density rational matrix (rank 4)
        rows = [
            [1, 0, 2, 0, 3, 1, 0, 4],
            [0, 1, 1, 0, 2, 0, 1, 3],
            [0, 0, 0, 1, 1, 2, 0, 1],
            [0, 0, 0, 0, 0, 1, 2, 5],
            [1, 1, 3, 0, 5, 1, 1, 7],
            [0, 1, 1, 1, 3, 3, 3, 9],
        ]
        m = Matrix(rows)
        assert m.rank() == 4
        reduced, pivots = m.rref()
        assert pivots == (0, 1, 3, 5)
        assert reduced.rows == 6 and reduced.cols == 8
        kernel = m.nullspace()
        assert len(kernel) == 4
        for vec in kernel:
            assert (m @ vec).is_zero()

        # Consistent rectangular overdetermined system (5 x 4, full column rank)
        over = Matrix([
            [2, 1, 0, 1],
            [1, 3, 1, 0],
            [0, 1, 2, 1],
            [1, 0, 1, 3],
            [3, 4, 1, 1],
        ])
        x_true = Matrix([[1], [2], [-1], [3]])
        rhs = over @ x_true
        assert over.solve(rhs) == x_true

        # Inconsistent overdetermined system raises ValueError
        bad_rhs = Matrix([[rhs[0, 0]], [rhs[1, 0]], [rhs[2, 0]], [rhs[3, 0]], [rhs[4, 0] + 1]])
        with pytest.raises(ValueError):
            over.solve(bad_rhs)

    def test_parametric_matrix_ops(self) -> None:
        t = S('t')
        m = Matrix([[t, 1], [2, t + 1]])
        assert (m.determinant() - (t * (t + 1) - 2)).expand() == E(0)
        inv = m.inverse()
        assert (m @ inv - Matrix.identity(2)).simplify().is_zero()
        assert m.rank() == 2


class TestMatrixBSpecialFunctions:
    """Matrix B: Special functions x {RealBall, ComplexBall, evalf/Float, sympy_bridge}."""

    def test_real_and_complex_ball_methods(self) -> None:
        half = RealBall(Fraction(1, 2), precision=192)
        zero = RealBall(0, precision=192)
        assert half.sin().overlaps(evaluate_ball(sr.sin(Q(1, 2)), precision=192))
        assert half.cos().overlaps(evaluate_ball(sr.cos(Q(1, 2)), precision=192))
        assert half.tan().overlaps(evaluate_ball(sr.tan(Q(1, 2)), precision=192))
        assert half.asin().overlaps(evaluate_ball(sr.asin(Q(1, 2)), precision=192))
        assert half.acos().overlaps(evaluate_ball(sr.acos(Q(1, 2)), precision=192))
        assert half.tanh().overlaps(evaluate_ball(sr.tanh(Q(1, 2)), precision=192))
        assert half.polylog(2).overlaps(evaluate_ball(func('PolyLog', 2, Q(1, 2)), precision=192))
        assert half.gamma().overlaps(evaluate_ball(sr.gamma(Q(1, 2)), precision=192))
        assert half.ln_gamma().overlaps(evaluate_ball(func('LogGamma', Q(1, 2)), precision=192))
        assert half.elliptic_k().overlaps(evaluate_ball(sr.elliptic_k(Q(1, 2)), precision=192))
        assert half.elliptic_e().overlaps(evaluate_ball(sr.elliptic_e(Q(1, 2)), precision=192))
        assert half.bessel_j(zero).overlaps(evaluate_ball(sr.besselj(0, Q(1, 2)), precision=192))
        assert half.erf().overlaps(evaluate_ball(sr.erf(Q(1, 2)), precision=192))
        assert half.erfc().overlaps(evaluate_ball(sr.erfc(Q(1, 2)), precision=192))
        assert half.erfi().overlaps(evaluate_ball(func('Erfi', Q(1, 2)), precision=192))

        z = ComplexBall.from_exact(Fraction(1, 2), Fraction(1, 3), precision=192)
        x = S('x')
        assert z.polylog(2).overlaps(evaluate_complex_ball(func('PolyLog', 2, x), {x: z}, precision=192))
        assert z.gamma().overlaps(evaluate_complex_ball(func('gamma', x), {x: z}, precision=192))
        assert z.erf().overlaps(evaluate_complex_ball(func('erf', x), {x: z}, precision=192))
        assert z.exp().overlaps(evaluate_complex_ball(sr.exp(x), {x: z}, precision=192))
        assert z.sin().overlaps(evaluate_complex_ball(sr.sin(x), {x: z}, precision=192))

    def test_high_precision_evalf_special_identities(self) -> None:
        # Li_2(1/2) = pi^2/12 - ln(2)^2/2 to 70+ digits
        lhs = Float(func('PolyLog', 2, Q(1, 2)), 80)
        rhs = Float(pi**2 / 12 - sr.log(2) ** 2 / 2, 80)
        assert abs(float(str(lhs)) - float(str(rhs))) < 1e-15
        assert str(lhs)[:72] == str(rhs)[:72]

        # Gamma(1/2) = sqrt(pi) to 70+ digits
        g_half = Float(sr.gamma(Q(1, 2)), 80)
        s_pi = Float(sqrt(pi), 80)
        assert str(g_half)[:72] == str(s_pi)[:72]

        # Zeta(2) = pi^2/6 to 70+ digits
        z2 = Float(sr.zeta(2), 80)
        p2_6 = Float(pi**2 / 6, 80)
        assert str(z2)[:72] == str(p2_6)[:72]

        # Real special functions at 60 digits (not truncated at f64 16 digits)
        for expr in (
            sr.elliptic_k(Q(1, 2)),
            sr.elliptic_e(Q(1, 2)),
            sr.besselj(0, 1),
            sr.erf(Q(1, 2)),
            func('Erfi', Q(1, 2)),
            sr.hyper([Q(1, 2), Q(1, 2)], [1], Q(1, 4)),
        ):
            val = Float(expr, 60)
            assert len(str(val).replace('.', '').replace('-', '')) >= 55

        # Complex special function high-precision evalf
        c_val = sr.ComplexFloat(func('PolyLog', 2, Q(1, 2) + I / 3), 50)
        assert len(str(c_val.real).replace('.', '').replace('-', '')) >= 45
        assert len(str(c_val.imag).replace('.', '').replace('-', '')) >= 45

    def test_sympy_bridge_special_roundtrip(self) -> None:
        x = sympy.Symbol('x')
        for sp_expr in (
            sympy.erfi(x),
            sympy.airyai(x),
            sympy.airybi(x),
            sympy.airyaiprime(x),
            sympy.airybiprime(x),
            sympy.digamma(x),
            sympy.trigamma(x),
            sympy.elliptic_k(x),
            sympy.hyper([sympy.Rational(1, 2)], [sympy.Rational(3, 2)], x),
        ):
            converted = from_sympy(sp_expr)
            back = to_sympy(converted)
            assert back == sp_expr


class TestMatrixCIdealsResultantsSolvers:
    """Matrix C: Ideals, elimination, Macaulay resultant, solve_real_system, together/cancel over Q(alpha)."""

    def test_groebner_and_ideal_over_algebraic_field(self) -> None:
        x, y = symbols('x y')
        s2 = sqrt(2)
        basis = groebner([x - s2, y - x**2], [x, y], order='lex')
        assert any((g - (y - 2)).simplify() == E(0) for g in basis)

        ideal = PolynomialIdeal([x - s2, y - x**2], [x, y])
        assert ideal.contains(y - 2)
        assert not ideal.contains(y - 3)
        assert ideal.normal_form(y - 2) == E(0)
        elim = ideal.eliminate([x])
        assert elim.variables == ['y']
        assert elim.contains(y - 2)

        # Complex Gaussian coefficients in ideal
        c_ideal = PolynomialIdeal([x - I, y - x**2], [x, y])
        assert c_ideal.contains(y + 1)

    def test_macaulay_resultant_over_algebraic_field(self) -> None:
        x, y = symbols('x y')
        # Common projective root [sqrt(2) : 1] => resultant vanishes
        assert macaulay_resultant([x**2 - 2 * y**2, x - sqrt(2) * y], [x, y]) == E(0)
        # Common projective root [I : 1] => resultant vanishes
        assert macaulay_resultant([x**2 + y**2, x - I * y], [x, y]) == E(0)

    def test_solve_real_system_algebraic_conjugate_exclusion(self) -> None:
        x, y = symbols('x y')
        sols = solve_real_system([x - sqrt(2), y - x**2], [x, y])
        assert len(sols) == 1
        rx, ry = sols[0]
        assert float(rx) > 0
        assert abs(float(rx) - 2**0.5) < 1e-12
        assert abs(float(ry) - 2.0) < 1e-12

    def test_together_cancel_gaussian_i_and_radicals(self) -> None:
        x = S('x')
        expr_i = (x**2 + 1) / (x - I)
        reduced = cancel(expr_i)
        assert (reduced - (x + I)).expand().simplify().without_conditions() == E(0)
        expr_rad = (x**2 - 2) / (x - sqrt(2))
        reduced_rad = together(expr_rad)
        assert (reduced_rad - (x + sqrt(2))).expand().simplify().without_conditions() == E(0)


class TestMatrixECalculusSeriesLimitsVerification:
    """Matrix E: diff x specials, Gaussian integration cert, symbolic series centers, opt-in limits & SMT/circuits."""

    def test_diff_registered_special_functions(self) -> None:
        x = S('x')
        d_ai = sr.diff(func('AiryAi', x**2), x)
        assert (d_ai - 2 * x * func('AiryAiPrime', x**2)).expand().simplify() == E(0)
        d_bi = sr.diff(func('AiryBi', 3 * x), x)
        assert (d_bi - 3 * func('AiryBiPrime', 3 * x)).expand().simplify() == E(0)
        d_hyp01 = sr.diff(func('Hypergeometric0F1', 2, x), x)
        assert (d_hyp01 - Q(1, 2) * func('HypergeometricPFQ', 0, 1, 3, x)).expand().simplify() == E(0)
        d_cheb = sr.diff(func('ChebyshevT', 3, x), x)
        assert (d_cheb - 3 * func('ChebyshevU', 2, x)).expand().simplify() == E(0)

    def test_gaussian_integration_and_certificate(self) -> None:
        x = S('x')
        assert (sr.integrate(I, x) - I * x).expand().simplify() == E(0)
        assert (sr.integrate(x + I, x) - (x**2 / 2 + I * x)).expand().simplify() == E(0)

    def test_series_symbolic_and_radical_centers(self) -> None:
        x, a = symbols('x a')
        s_pi = sr.sin(x).series(x, pi, 3)
        expected_pi = -(x - pi) + (x - pi) ** 3 / 6
        assert (s_pi - expected_pi).expand().simplify().without_conditions() == E(0)

        s_rad = (x**2).series(x, sqrt(2), 2)
        expected_rad = 2 + 2 * sqrt(2) * (x - sqrt(2)) + (x - sqrt(2)) ** 2
        assert (s_rad - expected_rad).expand().simplify().without_conditions() == E(0)

        s_sym = sr.series(x**2, x, a, 2)
        expected_sym = a**2 + 2 * a * (x - a) + (x - a) ** 2
        assert (s_sym - expected_sym).expand().simplify().without_conditions() == E(0)

    def test_opt_in_piecewise_and_complex_limits(self) -> None:
        from symrs.calculus import complex_limit, piecewise_limit

        x, a = symbols('x a')
        pw = piecewise_limit(sr.exp(a * x), x, sr.oo)
        assert pw.is_conditional
        assert len(pw.branches) >= 2
        assert pw._repr_latex_() and pw._repr_html_()

        pw_ord = piecewise_limit(sr.sin(x) / x, x, 0)
        assert not pw_ord.is_conditional
        assert pw_ord.result is not None and pw_ord.result == 1

        cx = complex_limit((x**2 + 1) / (x - I), x, I, direction=1)
        assert cx.is_finite
        assert (cx.value - 2 * I).expand().simplify() == E(0)
        assert cx._repr_latex_() and cx._repr_html_()

        cx_angle = complex_limit(x / sr.abs(x), x, 0, angle=pi / 2)
        assert cx_angle.is_finite
        assert (cx_angle.value - I).expand().simplify() == E(0)

    def test_smt_gaussian_real_polynomial_parity_and_affine_unsat(self) -> None:
        from symrs.verify import SmtFormula, SmtSolver

        x, y = symbols('x y')
        norm_sq = (x + I * y) * (x - I * y)
        f_ge = SmtFormula.ge(norm_sq, 0)
        f_cmp = SmtFormula.compare(norm_sq, '>=', 0)
        assert SmtSolver().solve(f_ge & f_cmp).is_sat

        # Non-real expressions must still be rejected
        with pytest.raises(ValueError):
            SmtFormula.compare(x + I * y, '>=', 0)

        # Affine UNSAT short-circuited cleanly via shared margin-LP
        unsat_formula = SmtFormula.gt(x, 1) & SmtFormula.lt(x, 0)
        assert SmtSolver().solve(unsat_formula).is_unsat
