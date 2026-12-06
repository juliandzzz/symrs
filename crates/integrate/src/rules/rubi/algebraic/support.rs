//! Shared parsing, polynomial arithmetic, and operator tables for curated chapter 1.

use num_rational::BigRational;
use num_traits::{One, ToPrimitive};
use symrs_core::{
    Expr, ExprView, Symbol,
    pattern::{ExprHead, Pattern},
};

use super::super::super::scalar::{binomial_coefficient, expression_is_zero, monomial_exponent};
use super::super::super::shape::{neg, typed};
use crate::RuleInput;

pub(super) const POLYNOMIAL_LIMIT: usize = 24;
pub(super) const MAX_INTEGER_EXPONENT: i64 = 10;
pub(super) const AFFINE_SUBSTITUTION: &str = "__cas_rubi_affine_t";
pub(super) const ODD_SUBSTITUTION: &str = "__cas_rubi_odd_t";

pub(super) fn product_pattern(_: &Symbol) -> Pattern {
    typed("product", ExprHead::Mul)
}

/// One power with a base recognized by a curated reduction.
pub(super) enum Base {
    Affine {
        offset: Expr,
        slope: Expr,
    },
    QuadraticBinomial {
        constant: Expr,
        square: Expr,
    },
    QuadraticTrinomial {
        constant: Expr,
        linear: Expr,
        square: Expr,
    },
    QuarticTrinomial {
        constant: Expr,
        square: Expr,
        quartic: Expr,
    },
}

impl Base {
    pub(super) fn coefficients(&self) -> Vec<Expr> {
        match self {
            Self::Affine { offset, slope } => vec![offset.clone(), slope.clone()],
            Self::QuadraticBinomial { constant, square } => {
                vec![constant.clone(), Expr::integer(0), square.clone()]
            }
            Self::QuadraticTrinomial {
                constant,
                linear,
                square,
            } => vec![constant.clone(), linear.clone(), square.clone()],
            Self::QuarticTrinomial {
                constant,
                square,
                quartic,
            } => vec![
                constant.clone(),
                Expr::integer(0),
                square.clone(),
                Expr::integer(0),
                quartic.clone(),
            ],
        }
    }
}

pub(super) struct Scan {
    pub(super) bases: Vec<(Base, BigRational)>,
    pub(super) polynomial: Vec<Expr>,
}

impl Scan {
    pub(super) fn degree(&self) -> usize {
        self.polynomial.len() - 1
    }
    pub(super) fn constant(&self) -> Option<&Expr> {
        (self.polynomial.len() == 1).then(|| &self.polynomial[0])
    }
}

pub(super) type FactorPairRefs<'a> = (
    &'a Expr,
    &'a Expr,
    &'a BigRational,
    &'a Expr,
    &'a Expr,
    &'a BigRational,
);

pub(super) type TrinomialPairRefs<'a> = (
    &'a Expr,
    &'a Expr,
    &'a Expr,
    &'a BigRational,
    &'a Expr,
    &'a Expr,
    &'a Expr,
    &'a BigRational,
);

pub(super) type QuarticQuadraticRefs<'a> = (
    &'a Expr,
    &'a Expr,
    &'a Expr,
    &'a BigRational,
    &'a Expr,
    &'a Expr,
    &'a BigRational,
);

pub(super) fn two_affines(scan: &Scan) -> Option<FactorPairRefs<'_>> {
    match scan.bases.as_slice() {
        [
            (
                Base::Affine {
                    offset: a,
                    slope: b,
                },
                m,
            ),
            (
                Base::Affine {
                    offset: c,
                    slope: d,
                },
                n,
            ),
        ] => Some((a, b, m, c, d, n)),
        _ => None,
    }
}

pub(super) fn one_affine(scan: &Scan) -> Option<(&Expr, &Expr, &BigRational)> {
    match scan.bases.as_slice() {
        [
            (
                Base::Affine {
                    offset: a,
                    slope: b,
                },
                m,
            ),
        ] => Some((a, b, m)),
        _ => None,
    }
}

pub(super) fn two_quadratic_binomials(scan: &Scan) -> Option<FactorPairRefs<'_>> {
    match scan.bases.as_slice() {
        [
            (
                Base::QuadraticBinomial {
                    constant: a,
                    square: b,
                },
                p,
            ),
            (
                Base::QuadraticBinomial {
                    constant: c,
                    square: d,
                },
                q,
            ),
        ] => Some((a, b, p, c, d, q)),
        _ => None,
    }
}

pub(super) fn two_quadratic_trinomials(scan: &Scan) -> Option<TrinomialPairRefs<'_>> {
    match scan.bases.as_slice() {
        [
            (
                Base::QuadraticTrinomial {
                    constant: a,
                    linear: b,
                    square: c,
                },
                p,
            ),
            (
                Base::QuadraticTrinomial {
                    constant: d,
                    linear: e,
                    square: f,
                },
                q,
            ),
        ] => Some((a, b, c, p, d, e, f, q)),
        _ => None,
    }
}

pub(super) fn two_quartics(scan: &Scan) -> Option<TrinomialPairRefs<'_>> {
    match scan.bases.as_slice() {
        [
            (
                Base::QuarticTrinomial {
                    constant: a,
                    square: b,
                    quartic: c,
                },
                p,
            ),
            (
                Base::QuarticTrinomial {
                    constant: d,
                    square: e,
                    quartic: f,
                },
                q,
            ),
        ] => Some((a, b, c, p, d, e, f, q)),
        _ => None,
    }
}

pub(super) fn quartic_and_quadratic(scan: &Scan) -> Option<QuarticQuadraticRefs<'_>> {
    if scan.bases.len() != 2 {
        return None;
    }
    let mut quartic = None;
    let mut quadratic = None;
    for (base, exponent) in &scan.bases {
        match base {
            Base::QuarticTrinomial {
                constant,
                square,
                quartic: leading,
            } => quartic = Some((constant, square, leading, exponent)),
            Base::QuadraticBinomial { constant, square } => {
                quadratic = Some((constant, square, exponent));
            }
            _ => return None,
        }
    }
    let (a, b, c, p) = quartic?;
    let (d, e, q) = quadratic?;
    Some((a, b, c, p, d, e, q))
}

pub(super) fn scan_product(input: &RuleInput<'_>) -> Option<Scan> {
    let ExprView::Mul(factors) = input.expression().view() else {
        return None;
    };
    let mut bases = Vec::new();
    let mut rest = Vec::new();
    for factor in factors {
        if let Some((base, exponent)) = explicit_power(factor) {
            bases.push((classify_base(base, input.variable())?, exponent));
        } else {
            rest.push(factor.clone());
        }
    }
    if bases.is_empty() {
        return None;
    }
    let polynomial = Expr::mul(rest);
    let polynomial = polynomial_coefficients(&polynomial, input.variable(), POLYNOMIAL_LIMIT)?;
    Some(Scan { bases, polynomial })
}

pub(super) fn explicit_power(factor: &Expr) -> Option<(&Expr, BigRational)> {
    match factor.view() {
        ExprView::Pow { base, exponent } => {
            Some((base, BigRational::from_integer(exponent.clone())))
        }
        ExprView::RationalPow { base, exponent } => Some((base, exponent.clone())),
        _ => None,
    }
}

pub(super) fn classify_base(base: &Expr, variable: &Symbol) -> Option<Base> {
    if let Some((offset, slope)) = affine_parts(base, variable) {
        return Some(Base::Affine { offset, slope });
    }
    if let Some((constant, square)) = quadratic_binomial_parts(base, variable) {
        return Some(Base::QuadraticBinomial { constant, square });
    }
    if let Some((constant, linear, square)) = quadratic_trinomial_parts(base, variable) {
        return Some(Base::QuadraticTrinomial {
            constant,
            linear,
            square,
        });
    }
    let (constant, square, quartic) = quartic_trinomial_parts(base, variable)?;
    Some(Base::QuarticTrinomial {
        constant,
        square,
        quartic,
    })
}

pub(super) fn affine_parts(expression: &Expr, variable: &Symbol) -> Option<(Expr, Expr)> {
    let coefficients = polynomial_coefficients(expression, variable, 1)?;
    (coefficients.len() == 2).then(|| (coefficients[0].clone(), coefficients[1].clone()))
}

pub(super) fn quadratic_binomial_parts(
    expression: &Expr,
    variable: &Symbol,
) -> Option<(Expr, Expr)> {
    let coefficients = polynomial_coefficients(expression, variable, 2)?;
    (coefficients.len() == 3 && expression_is_zero(&coefficients[1]))
        .then(|| (coefficients[0].clone(), coefficients[2].clone()))
}

pub(super) fn quadratic_trinomial_parts(
    expression: &Expr,
    variable: &Symbol,
) -> Option<(Expr, Expr, Expr)> {
    let coefficients = polynomial_coefficients(expression, variable, 2)?;
    (coefficients.len() == 3 && !expression_is_zero(&coefficients[1])).then(|| {
        (
            coefficients[0].clone(),
            coefficients[1].clone(),
            coefficients[2].clone(),
        )
    })
}

pub(super) fn quartic_trinomial_parts(
    expression: &Expr,
    variable: &Symbol,
) -> Option<(Expr, Expr, Expr)> {
    let coefficients = polynomial_coefficients(expression, variable, 4)?;
    (coefficients.len() == 5
        && expression_is_zero(&coefficients[1])
        && !expression_is_zero(&coefficients[2])
        && expression_is_zero(&coefficients[3]))
    .then(|| {
        (
            coefficients[0].clone(),
            coefficients[2].clone(),
            coefficients[4].clone(),
        )
    })
}

pub(super) fn polynomial_coefficients(
    expression: &Expr,
    variable: &Symbol,
    max_degree: usize,
) -> Option<Vec<Expr>> {
    let terms: &[Expr] = match expression.view() {
        ExprView::Add(terms) => terms,
        _ => std::slice::from_ref(expression),
    };
    let mut coefficients = vec![Expr::integer(0); max_degree + 1];
    for term in terms {
        let factors: &[Expr] = match term.view() {
            ExprView::Mul(factors) => factors,
            _ => std::slice::from_ref(term),
        };
        let mut degree = 0usize;
        let mut coefficient = Vec::new();
        for factor in factors {
            if factor.contains_symbol(variable) {
                let exponent = monomial_exponent(factor, variable)?;
                if exponent < 0 {
                    return None;
                }
                degree = degree.checked_add(usize::try_from(exponent).ok()?)?;
                if degree > max_degree {
                    return None;
                }
            } else {
                coefficient.push(factor.clone());
            }
        }
        coefficients[degree] += Expr::mul(coefficient);
    }
    while coefficients.len() > 1 && expression_is_zero(coefficients.last()?) {
        coefficients.pop();
    }
    Some(coefficients)
}

pub(super) fn polynomial_expr(coefficients: &[Expr], x: &Expr) -> Expr {
    let terms = coefficients
        .iter()
        .enumerate()
        .filter(|(_, coefficient)| !expression_is_zero(coefficient))
        .map(|(degree, coefficient)| {
            Expr::mul([
                coefficient.clone(),
                integer_power(x, degree as i64).expect("valid degree"),
            ])
        });
    Expr::add(terms)
}

pub(super) fn multiply_polynomials(
    left: &[Expr],
    right: &[Expr],
    limit: usize,
) -> Option<Vec<Expr>> {
    if left.len() + right.len() - 1 > limit + 1 {
        return None;
    }
    let mut product = vec![Expr::integer(0); left.len() + right.len() - 1];
    for (i, a) in left.iter().enumerate() {
        for (j, b) in right.iter().enumerate() {
            product[i + j] = Expr::add([product[i + j].clone(), Expr::mul([a.clone(), b.clone()])]);
        }
    }
    while product.len() > 1 && expression_is_zero(product.last()?) {
        product.pop();
    }
    (product.len() <= limit + 1).then_some(product)
}

pub(super) fn polynomial_power(base: &[Expr], exponent: usize, limit: usize) -> Option<Vec<Expr>> {
    let mut result = vec![Expr::integer(1)];
    for _ in 0..exponent {
        result = multiply_polynomials(&result, base, limit)?;
    }
    Some(result)
}

pub(super) fn integrate_polynomial(coefficients: &[Expr], x: &Expr) -> Option<Expr> {
    coefficients
        .iter()
        .enumerate()
        .filter(|(_, coefficient)| !expression_is_zero(coefficient))
        .map(|(degree, coefficient)| {
            Some(Expr::mul([
                coefficient.clone(),
                Expr::rational(1, (degree + 1) as i64).ok()?,
                integer_power(x, (degree + 1) as i64)?,
            ]))
        })
        .sum::<Option<Expr>>()
}

pub(super) fn affine_taylor_coefficients(
    coefficients: &[Expr],
    offset_offset: &Expr,
    slope: &Expr,
) -> Option<Vec<Expr>> {
    let degree = coefficients.len() - 1;
    let inverse_slope = Expr::pow(slope.clone(), -1).ok()?;
    let mut shifted = vec![Expr::integer(0); degree + 1];
    for (i, coefficient) in coefficients.iter().enumerate() {
        let scaled = Expr::mul([
            coefficient.clone(),
            integer_power(&inverse_slope, i as i64)?,
        ]);
        for (j, entry) in shifted.iter_mut().enumerate().take(i + 1) {
            let term = Expr::mul([
                scaled.clone(),
                Expr::integer(binomial_coefficient(i as i64, j as i64)),
                integer_power(&neg(offset_offset.clone()), (i - j) as i64)?,
            ]);
            *entry += term;
        }
    }
    Some(shifted)
}

pub(super) fn integer_power(base: &Expr, exponent: i64) -> Option<Expr> {
    if exponent == 0 {
        Some(Expr::integer(1))
    } else {
        Expr::pow(base.clone(), exponent).ok()
    }
}

pub(super) fn integer_value(value: &BigRational) -> Option<i64> {
    value.is_integer().then(|| value.numer().to_i64()).flatten()
}

pub(super) fn half_integer_value(value: &BigRational) -> Option<i64> {
    let doubled = value * BigRational::from_integer(2.into());
    integer_value(&doubled)
}

pub(super) fn bounded_exponent(value: &BigRational, numerator: i64, denominator: i64) -> bool {
    value
        .numer()
        .to_i64()
        .is_some_and(|value| value.unsigned_abs() <= numerator as u64)
        && value
            .denom()
            .to_i64()
            .is_some_and(|value| value <= denominator)
}

pub(super) fn rational(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}

pub(super) fn is_minus_one(value: &BigRational) -> bool {
    value.numer() == &(-1).into() && value.denom().is_one()
}

pub(super) fn coefficient_at(coefficients: &[Expr], index: usize) -> Expr {
    coefficients
        .get(index)
        .cloned()
        .unwrap_or_else(|| Expr::integer(0))
}
