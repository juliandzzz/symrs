//! Exact PF operators over constant extensions, including changing the local field.

use std::collections::HashMap;

use symrs::math::multivariate_ore::OreLimits;
use symrs::math::structures::algebraic_field::AlgebraicScalar;
use symrs::{ParseOptions, parse_expr_with};
use symrs_algebra::{AlgExtElem, RationalFunction};
use symrs_core::{CancellationToken, Cancelled, Expr, Symbol, with_cancellation};

use super::super::*;
use super::rational;

fn expr(text: &str) -> Expr {
    parse_expr_with(text, ParseOptions::mathematica()).unwrap()
}

fn operator<const N: usize>(
    coefficients: [&str; N],
) -> Result<PicardFuchsOperator<AlgebraicScalar>> {
    PicardFuchsOperator::from_exprs(Symbol::new("u"), coefficients.map(expr))
}

#[test]
fn spectators_survive_only_when_they_enter_the_indicial_row() -> Result<()> {
    let limits = FrobeniusLimits::default();
    let zero = Expr::integer(0);
    let ordinary = operator(["a", "0", "1"])?;
    assert!(ordinary.singular_points()?.is_empty());
    assert_eq!(
        ordinary.indicial_polynomial(Some(&zero), limits)?,
        Local::Rational([0, -1, 1].map(integer).to_vec())
    );
    assert_eq!(
        ordinary.indicial_polynomial(None, limits),
        Err(EllipticError::IrregularPoint)
    );
    assert!(matches!(
        ordinary.frobenius(Some(&zero), 2, limits)?,
        Local::Parametric(_)
    ));

    let euler = operator(["a", "u"])?;
    assert_eq!(euler.singular_points()?, std::slice::from_ref(&zero));
    for (point, coefficient) in [(Some(&zero), "a"), (None, "-a")] {
        assert_eq!(
            euler.indicial_polynomial(point, limits)?,
            Local::Algebraic(vec![
                AlgebraicScalar::from_expr(&expr(coefficient))?,
                scalar(1).into()
            ])
        );
    }
    assert!(matches!(
        euler.frobenius(Some(&zero), 2, limits),
        Err(EllipticError::IrrationalExponent)
    ));
    Ok(())
}

#[test]
fn moving_poles_ignore_scalar_content_and_spectator_denominators() -> Result<()> {
    let op = operator(["a*(u+b)^2/b", "(u-a)*(u+b)^2/b"])?;
    let point = expr("a");
    assert_eq!(op.singular_points()?, std::slice::from_ref(&point));
    assert_eq!(
        op.indicial_polynomial(Some(&point), FrobeniusLimits::default())?,
        Local::Algebraic(vec![AlgebraicScalar::from_expr(&point)?, scalar(1).into()])
    );
    let repeated = operator(["1/(u-a)^2", "1/(u-a)", "1"])?;
    assert_eq!(repeated.singular_points()?, [point]);
    assert_eq!(
        repeated.indicial_polynomial(Some(&expr("a")), FrobeniusLimits::default())?,
        Local::Rational([1, 0, 1].map(integer).to_vec())
    );
    let quadratic = operator(["1", "u^2-a"])?;
    assert_eq!(quadratic.singular_points()?.len(), 2);
    Ok(())
}

#[test]
fn spectator_degree_is_not_a_flow_degree_and_irregular_points_remain_errors() -> Result<()> {
    let zero = Expr::integer(0);
    let limits = FrobeniusLimits::default().with_max_input_degree(2);
    let op = operator(["a^17", "u^2"])?;
    assert_eq!(
        op.indicial_polynomial(Some(&zero), limits),
        Err(EllipticError::IrregularPoint)
    );
    assert!(matches!(
        op.indicial_polynomial(Some(&zero), limits.with_max_input_degree(1)),
        Err(EllipticError::Polynomial(
            PolynomialConversionError::DegreeLimit { .. }
        ))
    ));
    assert_eq!(
        op.indicial_polynomial(Some(&expr("u")), limits),
        Err(EllipticError::InvalidCenter)
    );
    Ok(())
}

#[test]
fn oscillator_coefficients_are_exact_in_both_parity_branches() -> Result<()> {
    let op = operator(["Sqrt[3]", "0", "1"])?;
    let zero = Expr::integer(0);
    let alpha = algebraic_center(&expr("Sqrt[3]"))?;
    let field = alpha.field();
    assert!(op.singular_points()?.is_empty());
    assert_eq!(op.coefficients()[0].to_expr()?, alpha.to_expr());
    let limits = FrobeniusLimits::default();
    assert_eq!(
        op.indicial_polynomial(Some(&zero), limits)?,
        Local::Algebraic(
            [0, -1, 1]
                .map(|n| AlgebraicScalar::from(scalar(n)))
                .to_vec()
        )
    );
    for order in [16, 64, 256] {
        let Local::Algebraic(basis) = op.frobenius(Some(&zero), order, limits)? else {
            panic!("lost quadratic field");
        };
        assert_eq!(basis.solutions().len(), 2);
        for (r, solution) in basis.solutions().iter().enumerate() {
            assert_eq!(solution.exponent(), &integer(r as i64));
            let a = solution.coefficients();
            assert_eq!(a.len(), order + 1);
            assert!(a[0].is_one());
            assert!(a[1].is_zero());
            for n in 2..=order {
                let k = (n + r) as i64;
                assert!(
                    a[n].mul(&field.from_rational(integer(k * (k - 1))))?
                        .add(&alpha.mul(&a[n - 2])?)?
                        .is_zero()
                );
            }
        }
    }
    assert_eq!(
        op.indicial_polynomial(None, limits),
        Err(EllipticError::IrregularPoint)
    );
    assert_eq!(
        op.frobenius(Some(&zero), 8, limits.with_max_order(7)),
        Err(EllipticError::LimitExceeded("series order"))
    );
    let token = CancellationToken::new();
    token.cancel();
    assert_eq!(
        with_cancellation(&token, || op.frobenius(Some(&zero), 8, limits)),
        Err(EllipticError::Cancelled(Cancelled::requested()))
    );
    Ok(())
}

#[test]
fn monic_poles_discard_conjugates_and_repeated_common_factors() -> Result<()> {
    let op = operator(["1/(u-Sqrt[3])", "1"])?;
    let alpha = algebraic_center(&expr("Sqrt[3]"))?;
    let point = alpha.to_expr();
    assert_eq!(op.singular_points()?, vec![point.clone()]);
    assert_eq!(
        operator(["(u+Sqrt[3])^2", "(u+Sqrt[3])^2*(u-Sqrt[3])"])?.singular_points()?,
        vec![point.clone()]
    );
    let (ring, ore) = op.to_ore()?;
    assert_eq!(ring.variables(), &[Symbol::new("u")]);
    assert_eq!(
        ring.apply(&ore, &expr("1/(u-Sqrt[3])"), OreLimits::default())?,
        Expr::integer(0)
    );
    for (center, expected) in [
        (Some(point), -1),
        (Some(alpha.neg().to_expr()), 0),
        (None, 1),
    ] {
        let Local::Algebraic(basis) =
            op.frobenius(center.as_ref(), 9, FrobeniusLimits::default())?
        else {
            panic!("expected quadratic coefficients");
        };
        assert_eq!(basis.first().exponent(), &integer(expected));
        if expected == -1 {
            assert!(
                basis.first().coefficients()[1..]
                    .iter()
                    .all(AlgExtElem::is_zero)
            );
        }
    }
    Ok(())
}

#[test]
fn source_initial_value_and_center_share_a_compositum() -> Result<()> {
    // y = u + Sqrt[3], L = d/du + Sqrt[3], y(Sqrt[2]) = Sqrt[2]+Sqrt[3].
    let op = operator(["Sqrt[3]", "1"])?;
    let Local::Algebraic(series) = op.analytic_solution(
        &expr("Sqrt[2]"),
        &expr("4 + Sqrt[3]*u"),
        &expr("Sqrt[2]+Sqrt[3]"),
        16,
        FrobeniusLimits::default(),
    )?
    else {
        panic!("expected a compositum");
    };
    let a = series.coefficients();
    assert_eq!(a[0].field().degree(), 4);
    assert!(a[1].is_one());
    assert!(a[2..].iter().all(AlgExtElem::is_zero));
    Ok(())
}

#[test]
fn algebraic_indicial_roots_and_parameter_specialization_remain_distinct() -> Result<()> {
    let limits = FrobeniusLimits::default();
    let op = operator(["a*Sqrt[3]", "u"])?;
    let zero = Expr::integer(0);
    assert!(op.frobenius(Some(&zero), 4, limits).is_err());
    assert!(op.singular_points().is_err());
    let op = op.specialize(&HashMap::from([(Symbol::new("a"), integer(1))]))?;
    let alpha = algebraic_center(&expr("Sqrt[3]"))?;
    assert_eq!(
        op.indicial_polynomial(Some(&zero), limits)?,
        Local::Algebraic(vec![AlgebraicScalar::constant(alpha), scalar(1).into()])
    );
    assert_eq!(
        op.frobenius(Some(&zero), 4, limits),
        Err(EllipticError::IrrationalExponent)
    );
    assert_eq!(
        operator(["1", "Sqrt[12]-2*Sqrt[3]"]),
        Err(EllipticError::ZeroLeadingCoefficient)
    );
    assert!(operator(["Sqrt[u]", "1"]).is_err());
    Ok(())
}

#[test]
fn paired_elliptic_gauge_agrees_with_rational_coordinate_pullback() -> Result<()> {
    // v = u/Sqrt[3]; compare L_u directly with the rational equation in v.
    const P: &str = "6*v/(3*v^2-1)+8*v/(4*v^2-3)+9*v/(9*v^2-8)-1/(v+1)";
    const Q: &str =
        "(864*v^5+1296*v^4-513*v^3-1191*v^2-105*v+153)/(4*(3*v^2-1)*(4*v^2-3)*(9*v^2-8)*(v+1))";
    let pullback = |s: &str| s.replace('v', "(u/Sqrt[3])");
    let op = operator([
        &format!("({})/3", pullback(Q)),
        &format!("({})/Sqrt[3]", pullback(P)),
        "1",
    ])?;
    let reference = PicardFuchsOperator::new(
        Symbol::new("v"),
        [Q, P, "1"].map(|s| RationalFunction::from_expr_algebraic(&expr(s)).unwrap()),
    )?;
    let limits = FrobeniusLimits::default();
    let roots = op.singular_points()?;
    assert_eq!(roots.len(), 7);
    let alpha = algebraic_center(&expr("Sqrt[3]"))?;
    assert!(roots.contains(&alpha.neg().to_expr()));
    assert!(!roots.contains(&alpha.to_expr()));
    for order in [8, 24, 48] {
        let reference = reference.frobenius(FrobeniusCenter::Finite(integer(0)), order, limits)?;
        let Local::Algebraic(actual) = op.frobenius(Some(&Expr::integer(0)), order, limits)? else {
            panic!("expected quadratic field");
        };
        for (a, b) in actual.solutions().iter().zip(reference.solutions()) {
            assert_eq!(a.exponent(), b.exponent());
            assert_eq!(a.coefficients().len(), order + 1);
            let mut power = alpha.field().one();
            for (coefficient, rational) in a.coefficients().iter().zip(b.coefficients()) {
                assert_eq!(
                    coefficient.mul(&power)?.as_rational().as_ref(),
                    Some(rational)
                );
                power = power.mul(&alpha)?;
            }
        }
    }
    for (center, expected, logarithmic) in [
        (Some(expr("1")), [integer(0), integer(0)], true),
        (Some(expr("Sqrt[8/3]")), [integer(0), rational(1, 2)], false),
        (Some(expr("-Sqrt[3]")), [integer(0), integer(2)], false),
        (Some(expr("Sqrt[3]")), [integer(0), integer(1)], false),
        (None, [integer(1), integer(2)], false),
    ] {
        let Local::Algebraic(basis) = op.frobenius(center.as_ref(), 5, limits)? else {
            panic!("expected algebraic coefficients");
        };
        assert_eq!(basis.is_logarithmic(), logarithmic);
        assert_eq!(
            basis
                .solutions()
                .iter()
                .map(|s| s.exponent().clone())
                .collect::<Vec<_>>(),
            expected
        );
    }
    Ok(())
}

#[test]
fn indexed_constant_is_not_a_free_parameter_and_cubic_series_reduces() -> Result<()> {
    let root = Expr::apply("Root", [expr("z^3 - 2"), Expr::integer(0)]);
    let op = PicardFuchsOperator::from_exprs(Symbol::new("u"), [root.clone(), Expr::integer(1)])?;
    let (ring, ore) = op.to_ore()?;
    assert_eq!(ring.variables(), &[Symbol::new("u")]);
    let image = ring.apply(&ore, &Expr::integer(1), OreLimits::default())?;
    assert_eq!(
        AlgebraicScalar::from_expr(&image)?,
        AlgebraicScalar::from_expr(&root)?
    );
    let Local::Algebraic(basis) =
        op.frobenius(Some(&Expr::integer(0)), 6, FrobeniusLimits::default())?
    else {
        panic!("expected a cubic extension");
    };
    let c = basis.first().coefficients();
    assert_eq!(c[3].as_rational(), Some(rational(-1, 3)));
    assert_eq!(c[6].as_rational(), Some(rational(1, 180)));
    Ok(())
}

#[test]
fn algebraic_frobenius_limits_apply_to_power_basis_polynomials() -> Result<()> {
    let op = operator(["Sqrt[3]*u^257", "-1"])?;
    let limits = FrobeniusLimits::default().with_max_input_degree(257);
    let zero = Expr::integer(0);
    let Local::Algebraic(basis) = op.frobenius(Some(&zero), 516, limits)? else {
        panic!("expected quadratic coefficients");
    };
    let a = basis.first().coefficients();
    assert_eq!(a[258].coefficient(1), rational(1, 258));
    assert_eq!(a[516].as_rational(), Some(rational(3, 2 * 258 * 258)));
    assert!(matches!(
        op.frobenius(Some(&zero), 516, limits.with_max_input_degree(256)),
        Err(EllipticError::Polynomial(
            PolynomialConversionError::DegreeLimit { .. }
        ))
    ));
    Ok(())
}

#[test]
fn repeated_root_logarithms_and_nome_retain_the_coefficient_field() -> Result<()> {
    // u y″ + y′ - α y = 0 gives a_n = α^n/(n!)² and b_n = -2 H_n a_n.
    let op = operator(["-Sqrt[3]", "1", "u"])?;
    let Local::Algebraic(basis) =
        op.frobenius(Some(&Expr::integer(0)), 4, FrobeniusLimits::default())?
    else {
        panic!("expected a quadratic extension");
    };
    let a = basis.first().coefficients();
    let b = basis.second()?.coefficients();
    assert_eq!(basis.second()?.log_coefficients(), &[a]);
    assert_eq!(a[1].coefficient(1), integer(1));
    assert_eq!(a[2].as_rational(), Some(rational(3, 4)));
    assert_eq!(b[1].coefficient(1), integer(-2));
    assert_eq!(b[2].as_rational(), Some(rational(-9, 4)));
    assert_eq!(basis.nome(&integer(1))?[2], b[1]);
    Ok(())
}

#[test]
fn parametric_frobenius_preserves_spectators_including_logarithms_and_nome() -> Result<()> {
    // y″ + m y = 0 at u = 0: regular basis cos(sqrt(m) u), sin(sqrt(m) u)/sqrt(m).
    let osc = operator(["m", "0", "1"])?;
    let Local::Parametric(basis) =
        osc.frobenius(Some(&Expr::integer(0)), 4, FrobeniusLimits::default())?
    else {
        panic!("expected parametric Frobenius basis");
    };
    let m = symrs_algebra::RationalFunction::variable(Symbol::new("m"));
    let a = basis.first().coefficients();
    let b = basis.second()?.coefficients();
    assert_eq!(a[0], symrs_algebra::RationalFunction::one());
    assert_eq!(a[1], symrs_algebra::RationalFunction::zero());
    assert_eq!(
        a[2],
        m.mul(&symrs_algebra::RationalFunction::from_rational(rational(
            -1, 2
        )))?
    );
    assert_eq!(b[0], symrs_algebra::RationalFunction::one());
    assert_eq!(
        b[2],
        m.mul(&symrs_algebra::RationalFunction::from_rational(rational(
            -1, 6
        )))?
    );

    // u y″ + y′ - m y = 0: logarithmic basis with a_1 = m, b_1 = -2m, nome[2] = -2m.
    let log_op = operator(["-m", "1", "u"])?;
    let Local::Parametric(log_basis) =
        log_op.frobenius(Some(&Expr::integer(0)), 3, FrobeniusLimits::default())?
    else {
        panic!("expected parametric logarithmic Frobenius basis");
    };
    let la = log_basis.first().coefficients();
    let lb = log_basis.second()?.coefficients();
    assert_eq!(log_basis.second()?.log_coefficients(), &[la]);
    assert_eq!(la[1], m);
    let neg_two_m = m.mul(&symrs_algebra::RationalFunction::from_rational(integer(-2)))?;
    assert_eq!(lb[1], neg_two_m);
    assert_eq!(log_basis.nome(&integer(1))?[2], neg_two_m);

    // Combining spectators with algebraic constants still reports SpectatorExtension.
    let mixed = operator(["m + Sqrt[3]", "0", "1"])?;
    assert!(matches!(
        mixed.frobenius(Some(&Expr::integer(0)), 2, FrobeniusLimits::default()),
        Err(EllipticError::SpectatorExtension)
    ));
    Ok(())
}
