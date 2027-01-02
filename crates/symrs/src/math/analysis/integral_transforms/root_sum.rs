use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive};

use crate::math::{
    AlgebraicRoot, BinaryPrecision, ComplexAlgebraicRoot, ExtensionError, HighPrecisionComplex,
    HighPrecisionReal, LAPLACE_TIME_DOMAIN_PREDICATE, MAX_NUMERIC_EVALUATION_DEPTH,
    MAX_NUMERIC_EVALUATION_NODES, MAX_PARTIAL_FRACTION_DEGREE, evaluate_complex,
};
use crate::{DomainCondition, Expr, ExprView, Polynomial, Symbol, UniPolynomial};

use super::unary_arg;

/// Constructs the formal sum of `body` over the distinct complex roots of a
/// nonzero `polynomial`.
///
/// `dummy` is bound in the polynomial and body. The result uses the inert expression
/// `RootSum(polynomial, dummy, body)`; generic `Expr` traversal and substitution are
/// structural and do not implement binder semantics for this head.
#[must_use]
pub fn root_sum(polynomial: &UniPolynomial, dummy: &Symbol, body: Expr) -> Expr {
    Expr::apply(
        "RootSum",
        [
            polynomial.to_polynomial(dummy).to_expr(),
            Expr::symbol(dummy.name()),
            body,
        ],
    )
}

/// Approximates a single irreducible `RootSum` at the supplied real bindings.
///
/// Accepts the inverse Laplace body format: a rational polynomial times at most
/// one exponential of a rational polynomial. The dummy is bound by the sum and
/// must not be supplied in `bindings`. Root locations are certified by rational
/// isolation, but the result is a rounded approximation, not an enclosure.
/// Returns `None` for unsupported forms, violated domain conditions, or evaluation
/// and isolation failures. All bindings must have the requested precision.
#[must_use]
pub fn evaluate_root_sum(
    expr: &Expr,
    bindings: &BTreeMap<Symbol, HighPrecisionReal>,
    precision: BinaryPrecision,
) -> Option<HighPrecisionReal> {
    let ExprView::Function {
        function,
        args: [polynomial, dummy, body],
    } = expr.view()
    else {
        return None;
    };
    let ExprView::Symbol(dummy) = dummy.view() else {
        return None;
    };
    if function.name() != "RootSum"
        || bindings.contains_key(dummy)
        || !expr
            .domain_conditions()
            .iter()
            .all(|guard| time_guard_satisfied(guard, bindings))
    {
        return None;
    }
    if !bounded_polynomial(polynomial)
        || polynomial.free_symbols_iter().any(|symbol| symbol != dummy)
    {
        return None;
    }
    let polynomial = Polynomial::from_expr(polynomial).ok()?;
    let polynomial =
        UniPolynomial::from_polynomial(&polynomial, dummy, MAX_PARTIAL_FRACTION_DEGREE).ok()?;
    let degree = polynomial.degree().filter(|degree| *degree > 0)?;
    let coefficients: Vec<_> = (0..=degree).map(|k| polynomial.coefficient(k)).collect();

    let (weight, exponent) = exponential_body(body)?;
    if !bounded_polynomial(&weight) || !exponent.is_none_or(bounded_polynomial) {
        return None;
    }
    let mut bindings: BTreeMap<_, _> = bindings
        .iter()
        .map(|(symbol, value)| {
            (
                symbol.clone(),
                HighPrecisionComplex::from_real(value.clone()),
            )
        })
        .collect();
    let mut sum = HighPrecisionReal::zero(precision);
    let mut accumulate = |root, paired| {
        bindings.insert(dummy.clone(), root);
        let value = evaluate_complex(&weight, &bindings, precision).ok()?;
        let value = if let Some(exponent) = exponent {
            let exponent = evaluate_complex(exponent, &bindings, precision).ok()?;
            let scale = exponent.real().exp().ok()?;
            let real = scale.checked_mul(&exponent.imaginary().cos().ok()?).ok()?;
            let imag = scale.checked_mul(&exponent.imaginary().sin().ok()?).ok()?;
            value
                .checked_mul(&HighPrecisionComplex::new(real, imag).ok()?)
                .ok()?
        } else {
            value
        };
        sum = sum.checked_add(value.real()).ok()?;
        if paired {
            sum = sum.checked_add(value.real()).ok()?;
        }
        Some(())
    };
    let decimals = (precision.bits() * 30_103).div_ceil(100_000) + 4;
    let mut real_count = 0;
    for index in 0..degree {
        match AlgebraicRoot::new(coefficients.iter().cloned(), index) {
            Ok(mut root) => {
                let value = midpoint(root.refine(decimals), precision)?;
                accumulate(HighPrecisionComplex::from_real(value), false)?;
                real_count += 1;
            }
            Err(ExtensionError::RootIndexOutOfBounds { .. }) => break,
            Err(_) => return None,
        }
    }
    // With real coefficients and bindings, conjugate roots contribute twice Re(body).
    for index in (0..degree - real_count).step_by(2) {
        let mut root = ComplexAlgebraicRoot::new(coefficients.iter().cloned(), index).ok()?;
        let (real, imaginary) = root.refine(decimals).ok()?;
        let point =
            HighPrecisionComplex::new(midpoint(real, precision)?, midpoint(imaginary, precision)?)
                .ok()?;
        accumulate(point, true)?;
    }
    Some(sum)
}

fn time_guard_satisfied(
    guard: &DomainCondition,
    bindings: &BTreeMap<Symbol, HighPrecisionReal>,
) -> bool {
    let DomainCondition::Predicate { name, args } = guard else {
        return false;
    };
    if name.as_ref() != LAPLACE_TIME_DOMAIN_PREDICATE {
        return false;
    }
    match args.as_ref() {
        [time] => match time.view() {
            ExprView::Rational(value) => !value.is_negative(),
            ExprView::Symbol(symbol) => bindings
                .get(symbol)
                .is_some_and(|value| !value.is_negative()),
            _ => false,
        },
        _ => false,
    }
}

fn exponential_body(body: &Expr) -> Option<(Expr, Option<&Expr>)> {
    let factors = match body.view() {
        ExprView::Mul(factors) => factors,
        _ => std::slice::from_ref(body),
    };
    let mut exponent = None;
    let mut weight = Vec::new();
    for factor in factors {
        if let Some(argument) = unary_arg(factor, "exp") {
            if exponent.replace(argument).is_some() {
                return None;
            }
        } else {
            weight.push(factor.clone());
        }
    }
    Some((Expr::mul(weight), exponent))
}

fn bounded_polynomial(expr: &Expr) -> bool {
    let mut remaining = MAX_NUMERIC_EVALUATION_NODES;
    polynomial_degree(expr, MAX_NUMERIC_EVALUATION_DEPTH, &mut remaining).is_some()
}

fn polynomial_degree(expr: &Expr, depth: usize, remaining: &mut usize) -> Option<usize> {
    let depth = depth.checked_sub(1)?;
    *remaining = remaining.checked_sub(1)?;
    let degree = match expr.view() {
        ExprView::Rational(_) => 0,
        ExprView::Symbol(_) => 1,
        ExprView::Add(terms) => terms.iter().try_fold(0, |degree, term| {
            Some(degree.max(polynomial_degree(term, depth, remaining)?))
        })?,
        ExprView::Mul(factors) => factors.iter().try_fold(0usize, |degree, factor| {
            degree.checked_add(polynomial_degree(factor, depth, remaining)?)
        })?,
        ExprView::Pow { base, exponent } => {
            polynomial_degree(base, depth, remaining)?.checked_mul(exponent.to_usize()?)?
        }
        _ => return None,
    };
    (degree <= MAX_PARTIAL_FRACTION_DEGREE).then_some(degree)
}

fn midpoint(
    bounds: (&BigRational, &BigRational),
    precision: BinaryPrecision,
) -> Option<HighPrecisionReal> {
    HighPrecisionReal::from_rational(&((bounds.0 + bounds.1) / BigInt::from(2)), precision).ok()
}
