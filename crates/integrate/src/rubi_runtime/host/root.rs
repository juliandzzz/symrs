use num_rational::BigRational;
use num_traits::{ToPrimitive, Zero};
use symrs::math::real_roots;
use symrs::{FactorizationOutcome, Polynomial, PolynomialFactor, factor_univariate_polynomial};
use symrs_core::{Expr, ExprView, Symbol};

const MAX_DEGREE: u32 = 3;

pub(super) fn eval(args: &[Expr]) -> Option<Expr> {
    let [expression, variable, index] = args else {
        return None;
    };
    if !variable.domain_conditions().is_empty() || !index.domain_conditions().is_empty() {
        return None;
    }
    let variable = variable.as_symbol()?;
    let index = index.as_rational().filter(|n| n.is_integer())?;
    let mut index = index.to_u32().filter(|n| (1..=MAX_DEGREE).contains(n))?;

    // The two Rubi callers supply expanded cubics. Restrict conversion to scalar
    // monomials so a symbolic power/product cannot expand before the algebra limits apply.
    let terms = match expression.view() {
        ExprView::Add(terms) => terms,
        _ => std::slice::from_ref(expression),
    };
    if !terms.iter().all(|term| is_scalar_monomial(term, variable)) {
        return None;
    }
    let polynomial = Polynomial::from_expr(expression).ok()?;
    let FactorizationOutcome::Complete(factors) = factor_univariate_polynomial(&polynomial).ok()?
    else {
        return None;
    };
    let rational: Vec<_> = factors.factors().iter().filter_map(rational_root).collect();
    if rational.is_empty() {
        return None;
    }

    // Wolfram indexes real roots first, in increasing order. Sturm intervals isolate
    // distinct roots, so recover the multiplicity of each rational root from its factor.
    let mut real = real_roots(&polynomial).ok()?;
    real.sort_unstable_by(|a, b| {
        a.isolating_interval()
            .lower()
            .cmp(b.isolating_interval().lower())
    });
    for root in real {
        let rational = rational
            .iter()
            .find(|(value, _)| root.isolating_interval().contains(value));
        // A nonrational root has degree at least two and cannot repeat in a cubic.
        let multiplicity = rational.map_or(1, |(_, multiplicity)| *multiplicity);
        if index <= multiplicity {
            return rational.map(|(value, _)| Expr::from_normalized_rational(value.clone()));
        }
        index -= multiplicity;
    }
    None
}

fn is_scalar_monomial(term: &Expr, variable: &Symbol) -> bool {
    let power = match term.view() {
        ExprView::Rational(_) => return true,
        ExprView::Mul([coefficient, power]) if coefficient.as_rational().is_some() => power,
        _ => term,
    };
    match power.view() {
        ExprView::Symbol(symbol) => symbol == variable,
        ExprView::Pow { base, exponent } => {
            base.as_symbol() == Some(variable) && exponent.to_u32().is_some_and(|n| n <= MAX_DEGREE)
        }
        _ => false,
    }
}

fn rational_root(factor: &PolynomialFactor) -> Option<(BigRational, u32)> {
    let polynomial = factor.polynomial();
    let (exponents, leading) = polynomial
        .terms()
        .max_by_key(|(exponents, _)| exponents[0])
        .expect("a polynomial factor is nonconstant");
    if exponents != [1] {
        return None;
    }
    let value = polynomial
        .terms()
        .find(|(exponents, _)| *exponents == [0])
        .map_or_else(BigRational::zero, |(_, constant)| -constant / leading);
    Some((value, factor.multiplicity()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use symrs::math::parse_mathematica;
    use symrs_core::DomainCondition;

    fn root(polynomial: &str, index: i64) -> Option<Expr> {
        eval(&[
            parse_mathematica(polynomial).unwrap(),
            Expr::symbol("x"),
            Expr::integer(index),
        ])
    }

    #[test]
    fn selects_the_rational_third_root_of_both_authored_cubics() {
        // 1.3.2:43 with (a,b,c,d,e) = (1,-2,4,-3,1), and :51 with (1,-2,0,1,1).
        for polynomial in ["5 - 10 x + 5 x^3", "-3 + 6 x + 12 x^2 - 15 x^3"] {
            assert_eq!(root(polynomial, 1), None);
            assert_eq!(root(polynomial, 2), None);
            assert_eq!(root(polynomial, 3), Some(Expr::integer(1)));
        }
    }

    #[test]
    fn counts_irrational_real_roots_but_places_complex_roots_after_real_ones() {
        // (2 x - 1)(x^2 - 2) and (2 x - 1)(x^2 + 2).
        let half = Some(Expr::rational(1, 2).unwrap());
        assert_eq!(root("2 - 4 x - x^2 + 2 x^3", 1), None);
        assert_eq!(root("2 - 4 x - x^2 + 2 x^3", 2), half);
        assert_eq!(root("2 - 4 x - x^2 + 2 x^3", 3), None);
        assert_eq!(root("-2 + 4 x - x^2 + 2 x^3", 1), half);
        assert_eq!(root("-2 + 4 x - x^2 + 2 x^3", 2), None);
        assert_eq!(root("-2 + 4 x - x^2 + 2 x^3", 3), None);
    }

    #[test]
    fn counts_repeated_roots_with_multiplicity() {
        // x^2(x - 1) and (x - 1)^3.
        assert_eq!(root("x^3 - x^2", 1), Some(Expr::integer(0)));
        assert_eq!(root("x^3 - x^2", 2), Some(Expr::integer(0)));
        assert_eq!(root("x^3 - x^2", 3), Some(Expr::integer(1)));
        for index in 1..=3 {
            assert_eq!(root("x^3 - 3 x^2 + 3 x - 1", index), Some(Expr::integer(1)));
        }
    }

    #[test]
    fn rejects_coefficients_over_the_exact_algebra_limit() {
        let x = Expr::symbol("x");
        let coefficient = Expr::pow(Expr::integer(2), 16_384).unwrap();
        let polynomial = Expr::add([coefficient, x.clone()]);
        assert_eq!(eval(&[polynomial, x, Expr::integer(1)]), None);
    }

    #[test]
    fn rejects_missing_or_unsupported_roots_and_restricted_arguments() {
        for (polynomial, index) in [
            ("0", 1),
            ("4", 1),
            ("1 + x^2", 1),
            ("x - 1", 2),
            ("x^2 - 1", 3),
            ("x^3 - 1", 0),
            ("x^3 - 1", -1),
            ("x^3 - 1", 4),
            ("x^4 - 1", 1),
            ("a x - 1", 1),
            ("x^(-1) - 1", 1),
            ("Sin[x] - 1", 1),
        ] {
            assert_eq!(root(polynomial, index), None, "{polynomial}, {index}");
        }
        let x = Expr::symbol("x");
        let one = Expr::integer(1);
        let restricted = |u: &Expr| u.with_domain_condition(DomainCondition::NonZero(x.clone()));
        assert_eq!(eval(&[x.clone(), x.clone()]), None);
        assert_eq!(eval(&[x.clone(), one.clone(), one.clone()]), None);
        assert_eq!(
            eval(&[x.clone(), x.clone(), Expr::rational(3, 2).unwrap()]),
            None
        );
        assert_eq!(eval(&[restricted(&x), x.clone(), one.clone()]), None);
        assert_eq!(eval(&[x.clone(), restricted(&x), one.clone()]), None);
        assert_eq!(eval(&[x.clone(), x.clone(), restricted(&one)]), None);
    }
}
