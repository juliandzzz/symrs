//! Exact Padé approximation of formal power series at zero.

use num_bigint::BigUint;
use num_rational::BigRational;
use num_traits::Zero;
use symrs_algebra::{
    ParametricPolynomial, ParametricPolynomialError, RationalFunction, RationalFunctionError,
    RationalFunctionMatrix, RationalFunctionMatrixError,
};
use symrs_core::rewrite::{RewriteRule, rewrite_bottom_up};
use thiserror::Error;

use crate::math::analysis::series::{MAX_TAYLOR_SERIES_POWER_EXPONENT, SeriesError, taylor_series};
use crate::{DomainCondition, Expr, ExprError, ExprView, Symbol};

/// Upper bound on `m + n` for the dense exact algorithms.
pub const MAX_PADE_ORDER: usize = 64;

/// Exact construction route; both routes verify the same coefficient identity.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PadeMethod {
    /// Solve the homogeneous denominator equations over the coefficient field.
    LinearSystem,
    /// Use reciprocal divisions of the reversed series (a Viskovatov-type continued fraction).
    ContinuedFraction,
}

/// A formal Padé approximant `P(x)/Q(x)` with `Q(0) = 1`.
///
/// Coefficients are stored in ascending powers. The denominator has the least
/// degree compatible with the requested contact; neither polynomial has trailing
/// zeros, and the zero numerator is the empty slice.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PadeApproximant {
    numerator: Vec<RationalFunction>,
    denominator: Vec<RationalFunction>,
    source: Option<(Symbol, Vec<DomainCondition>)>,
}

impl PadeApproximant {
    /// Coefficients of `P` in ascending powers.
    pub fn numerator(&self) -> &[RationalFunction] {
        &self.numerator
    }

    /// Coefficients of `Q` in ascending powers; the first coefficient is one.
    pub fn denominator(&self) -> &[RationalFunction] {
        &self.denominator
    }

    /// Builds a guarded expression, retaining conditions from the source Taylor expansion.
    ///
    /// # Errors
    /// Rejects a variable occurring in a coefficient or different from the source expansion variable.
    pub fn to_expr(&self, variable: &Symbol) -> Result<Expr, PadeError> {
        if let Some((source_variable, _)) = &self.source
            && source_variable != variable
        {
            return Err(PadeError::VariableMismatch(source_variable.clone()));
        }
        if self.numerator.iter().chain(&self.denominator).any(|c| {
            c.numerator().variables().contains(variable)
                || c.denominator().variables().contains(variable)
        }) {
            return Err(PadeError::VariableInCoefficient(variable.clone()));
        }
        let x = Expr::symbol(variable.name());
        let polynomial = |coefficients: &[RationalFunction]| {
            coefficients
                .iter()
                .rev()
                .try_fold(Expr::integer(0), |sum, c| {
                    Ok::<_, RationalFunctionError>(Expr::add([
                        Expr::mul([sum, x.clone()]),
                        c.to_expr()?,
                    ]))
                })
        };
        let inverse = Expr::pow(polynomial(&self.denominator)?, -1)?;
        let quotient = Expr::mul([polynomial(&self.numerator)?, inverse]);
        Ok(match &self.source {
            Some((_, conditions)) => quotient.with_conditions(conditions.iter().cloned()),
            None => quotient,
        })
    }

    /// Converts the value to the rational-function field, discarding expression guards.
    ///
    /// # Errors
    /// Rejects incompatible expansion variables or a failed exact conversion.
    pub fn to_rational_function(&self, variable: &Symbol) -> Result<RationalFunction, PadeError> {
        Ok(RationalFunction::from_expr_algebraic(
            &self.to_expr(variable)?,
        )?)
    }
}

/// Errors in exact Padé approximation or conversion.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum PadeError {
    #[error("Padé order {requested} exceeds the supported maximum {maximum}")]
    OrderLimit { requested: usize, maximum: usize },
    #[error("Padé requires {required} coefficients, received {actual}")]
    IncompletePrefix { required: usize, actual: usize },
    #[error("rational coefficient at degree {degree} has zero denominator")]
    InvalidRational { degree: usize },
    #[error("no Padé denominator with nonzero constant coefficient matches the requested order")]
    NoRegularDenominator,
    #[error("Padé residual is nonzero at degree {degree}")]
    VerificationFailed { degree: usize },
    #[error("Padé expansion variable {0} also occurs in a coefficient")]
    VariableInCoefficient(Symbol),
    #[error("Padé approximation used expansion variable {0}")]
    VariableMismatch(Symbol),
    #[error("rational expression has a pole at the Taylor center")]
    PoleAtCenter,
    #[error(transparent)]
    Taylor(#[from] SeriesError),
    #[error(transparent)]
    Arithmetic(#[from] RationalFunctionError),
    #[error(transparent)]
    Matrix(#[from] RationalFunctionMatrixError),
    #[error(transparent)]
    Polynomial(#[from] ParametricPolynomialError),
    #[error(transparent)]
    Expression(#[from] ExprError),
}

/// Constructs the `[m/n]` approximant from rational coefficients by exact linear algebra.
/// Only coefficients through degree `m + n` are used.
///
/// # Errors
/// Rejects invalid rationals, incomplete prefixes, excessive orders, and defects
/// for which no regular approximant has the requested contact.
pub fn pade_from_rationals(
    coefficients: &[BigRational],
    m: usize,
    n: usize,
) -> Result<PadeApproximant, PadeError> {
    let c = prefix(coefficients, checked_order(m, n)?)?
        .iter()
        .enumerate()
        .map(|(degree, c)| {
            let (numerator, denominator) = c.clone().into_raw();
            if denominator.is_zero() {
                return Err(PadeError::InvalidRational { degree });
            }
            Ok(RationalFunction::from_rational(BigRational::new(
                numerator,
                denominator,
            )))
        })
        .collect::<Result<Vec<_>, _>>()?;
    construct(&c, m, n, PadeMethod::LinearSystem)
}

/// Constructs the `[m/n]` approximant over the rational-function coefficient field.
/// Only coefficients through `m + n` are used. Parameters are algebraically
/// independent; specializing them can change the degrees or the existence of an approximant.
///
/// # Errors
/// Rejects incomplete prefixes, excessive orders, and defects for which no
/// normalized denominator has the requested contact. Propagates exact arithmetic errors.
pub fn pade_from_coefficients(
    coefficients: &[RationalFunction],
    m: usize,
    n: usize,
    method: PadeMethod,
) -> Result<PadeApproximant, PadeError> {
    construct(prefix(coefficients, checked_order(m, n)?)?, m, n, method)
}

/// Constructs the `[m/n]` approximant of the formal Taylor series at zero.
///
/// With rational coefficients this accepts the Taylor engine grammar plus
/// `tan(u)` when `u(0)` is zero. With symbolic parameters the input must be a
/// rational expression in the expansion variable and parameters. The result
/// has formal contact only; it does not certify convergence or analyticity.
///
/// # Errors
/// Rejects expressions outside that grammar, poles, excessive orders, and
/// defects without a regular approximant of the requested type.
pub fn pade_from_expr(
    expression: &Expr,
    variable: &Symbol,
    m: usize,
    n: usize,
    method: PadeMethod,
) -> Result<PadeApproximant, PadeError> {
    let order = checked_order(m, n)?;
    let (coefficients, conditions) = if has_parameter(expression, variable) {
        (
            rational_taylor_prefix(expression, variable, order)?,
            expression.domain_conditions().to_vec(),
        )
    } else {
        let lowered = rewrite_bottom_up(expression, &LowerTangent)?;
        let series = taylor_series(&lowered, variable, order)?;
        let coefficients = series
            .coefficients()
            .iter()
            .cloned()
            .map(RationalFunction::from_rational)
            .collect();
        (coefficients, series.domain_conditions().to_vec())
    };
    let mut approximant = construct(&coefficients, m, n, method)?;
    approximant.source = Some((variable.clone(), conditions));
    Ok(approximant)
}

fn checked_order(m: usize, n: usize) -> Result<usize, PadeError> {
    let requested = m.saturating_add(n);
    if requested > MAX_PADE_ORDER {
        return Err(PadeError::OrderLimit {
            requested,
            maximum: MAX_PADE_ORDER,
        });
    }
    Ok(requested)
}

fn prefix<T>(coefficients: &[T], order: usize) -> Result<&[T], PadeError> {
    coefficients
        .get(..=order)
        .ok_or(PadeError::IncompletePrefix {
            required: order + 1,
            actual: coefficients.len(),
        })
}

fn construct(
    c: &[RationalFunction],
    m: usize,
    n: usize,
    method: PadeMethod,
) -> Result<PadeApproximant, PadeError> {
    let mut denominator = match method {
        PadeMethod::LinearSystem => matrix_denominator(c, m, n)?,
        PadeMethod::ContinuedFraction => fraction_denominator(c, n)?,
    };
    trim(&mut denominator);
    let mut numerator = Vec::with_capacity(m + 1);
    for k in 0..=m + n {
        let coefficient = convolution_at(c, &denominator, k)?;
        if k <= m {
            numerator.push(coefficient);
        } else if !coefficient.is_zero() {
            return Err(PadeError::VerificationFailed { degree: k });
        }
    }
    trim(&mut numerator);
    Ok(PadeApproximant {
        numerator,
        denominator,
        source: None,
    })
}

fn trim(coefficients: &mut Vec<RationalFunction>) {
    while coefficients.last().is_some_and(RationalFunction::is_zero) {
        coefficients.pop();
    }
}

fn matrix_denominator(
    c: &[RationalFunction],
    m: usize,
    n: usize,
) -> Result<Vec<RationalFunction>, PadeError> {
    // Put q_0 last so ascending-degree pivots choose the least-degree denominator.
    let columns = (1..=n).chain(std::iter::once(0));
    let entries = (m + 1..=m + n)
        .flat_map(|k| {
            columns.clone().map(move |j| {
                k.checked_sub(j)
                    .map_or_else(RationalFunction::zero, |i| c[i].clone())
            })
        })
        .collect();
    let basis = RationalFunctionMatrix::new(n, n + 1, entries)?.nullspace_basis()?;
    let column = (0..basis.columns())
        .rfind(|&j| !basis[(n, j)].is_zero())
        .ok_or(PadeError::NoRegularDenominator)?;
    // A nonzero last coordinate can only be the unit at the last free column.
    assert!(basis[(n, column)].is_one());
    Ok(std::iter::once(RationalFunction::one())
        .chain((0..n).map(|row| basis[(row, column)].clone()))
        .collect())
}

fn fraction_denominator(
    c: &[RationalFunction],
    n: usize,
) -> Result<Vec<RationalFunction>, PadeError> {
    // At infinity t^(m-n) f(1/t) is known through t^(-2n). A type [m/n]
    // approximant becomes a rational with denominator degree at most n.
    // Descending reciprocal divisions produce convergent denominators D_i(t).
    let t = Symbol::new("__pade_reciprocal_indeterminate");
    let x = ParametricPolynomial::indeterminate(t.clone());
    let mut a = c
        .iter()
        .try_fold(ParametricPolynomial::zero(t.clone()), |poly, c| {
            poly.mul(&x)?
                .add(&ParametricPolynomial::constant(t.clone(), c.clone()))
        })?;
    let mut b = ParametricPolynomial::one(t.clone());
    for _ in 0..2 * n {
        b = b.mul(&x)?;
    }
    let mut older = ParametricPolynomial::one(t.clone());
    let mut previous = ParametricPolynomial::zero(t);
    let denominator = loop {
        let (part, remainder) = a.div_rem(&b)?;
        let current = part.mul(&previous)?.add(&older)?;
        let Some(remainder_degree) = remainder.degree() else {
            break current;
        };
        let d = current.degree().expect("nonzero convergent denominator");
        let next_d = d + b.degree().expect("nonzero Euclidean divisor") - remainder_degree;
        if next_d > n {
            // The error has order d + next_d at infinity. A distinct rational with
            // denominator degree <= n could differ from this convergent only through order d + n.
            if d + next_d <= 2 * n {
                return Err(PadeError::NoRegularDenominator);
            }
            break current;
        }
        (a, b) = (b, remainder);
        (older, previous) = (previous, current);
    };
    let monic = denominator.monic()?;
    let degree = monic.degree().expect("nonzero convergent denominator");
    Ok((0..=degree).rev().map(|k| monic.coefficient(k)).collect())
}

fn convolution_at(
    a: &[RationalFunction],
    b: &[RationalFunction],
    k: usize,
) -> Result<RationalFunction, RationalFunctionError> {
    b.iter()
        .take(k + 1)
        .enumerate()
        .try_fold(RationalFunction::zero(), |sum, (j, b)| {
            sum.add(&a[k - j].mul(b)?)
        })
}

fn has_parameter(expression: &Expr, variable: &Symbol) -> bool {
    match expression.view() {
        ExprView::Symbol(symbol) => symbol != variable,
        _ => expression
            .children()
            .iter()
            .any(|child| has_parameter(child, variable)),
    }
}

fn rational_taylor_prefix(
    expression: &Expr,
    variable: &Symbol,
    order: usize,
) -> Result<Vec<RationalFunction>, PadeError> {
    // The algebraic conversion expands full powers, unlike truncated Taylor arithmetic.
    let limit = BigUint::from(MAX_TAYLOR_SERIES_POWER_EXPONENT);
    let mut pending = vec![expression];
    while let Some(node) = pending.pop() {
        if let ExprView::Pow { exponent, .. } = node.view()
            && exponent.magnitude() > &limit
        {
            return Err(SeriesError::PowerLimitExceeded {
                requested: BigUint::clone(exponent.magnitude()).into(),
                maximum: MAX_TAYLOR_SERIES_POWER_EXPONENT,
            }
            .into());
        }
        pending.extend(node.children());
    }
    let value = RationalFunction::from_expr_algebraic(expression)?;
    let p = ParametricPolynomial::from_expr(&value.numerator().to_expr(), variable)?;
    let q = ParametricPolynomial::from_expr(&value.denominator().to_expr(), variable)?;
    let q0 = q.coefficient(0);
    if q0.is_zero() {
        return Err(PadeError::PoleAtCenter);
    }
    let tail: Vec<_> = (1..=q.degree().expect("Q(0) is nonzero").min(order))
        .map(|k| q.coefficient(k))
        .collect();
    let mut c = Vec::with_capacity(order + 1);
    for k in 0..=order {
        let product = if k == 0 {
            RationalFunction::zero()
        } else {
            convolution_at(&c, &tail, k - 1)?
        };
        c.push(p.coefficient(k).sub(&product)?.div(&q0)?);
    }
    Ok(c)
}

struct LowerTangent;

impl RewriteRule for LowerTangent {
    fn apply(&self, expression: &Expr) -> Option<Expr> {
        let ExprView::Function {
            function,
            args: [argument],
        } = expression.view()
        else {
            return None;
        };
        if function.name() != "tan" {
            return None;
        }
        let sin = Expr::apply("sin", [argument.clone()]);
        let cos = Expr::apply("cos", [argument.clone()]);
        Some(Expr::mul([
            sin,
            Expr::pow(cos, -1).expect("unevaluated cosine is not structural zero"),
        ]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_bigint::BigInt;

    const METHODS: [PadeMethod; 2] = [PadeMethod::LinearSystem, PadeMethod::ContinuedFraction];

    #[test]
    fn taylor_approximants_have_known_normalized_coefficients() {
        let v = Symbol::new("x");
        let x = Expr::symbol(v.name());
        let cases: [(_, _, _, &[_], &[_]); 4] = [
            ("exp", 2, 12, &[12, 6, 1], &[12, -6, 1]),
            ("exp", 3, 60, &[60, 36, 9, 1], &[60, -24, 3]),
            ("tan", 1, 3, &[0, 3], &[3, 0, -1]),
            ("log", 2, 6, &[0, 6, 3], &[6, 6, 1]),
        ];
        for (head, m, scale, p, q) in cases {
            let coefficients = |raw: &[i64]| {
                raw.iter()
                    .map(|&c| {
                        RationalFunction::from_rational(BigRational::new(c.into(), scale.into()))
                    })
                    .collect::<Vec<_>>()
            };
            let argument = if head == "log" {
                Expr::add([Expr::integer(1), x.clone()])
            } else {
                x.clone()
            };
            let f = Expr::apply(head, [argument]);
            let (p, q) = (coefficients(p), coefficients(q));
            for method in METHODS {
                let result = pade_from_expr(&f, &v, m, 2, method).unwrap();
                assert_eq!(result.numerator(), p);
                assert_eq!(result.denominator(), q);
            }
        }
    }

    #[test]
    fn symbolic_taylor_retains_parameters_and_source_guard() {
        let v = Symbol::new("x");
        let a = Expr::symbol("a");
        let f = Expr::pow(Expr::add([a.clone(), Expr::symbol(v.name())]), -1).unwrap();
        for method in METHODS {
            let result = pade_from_expr(&f, &v, 0, 2, method).unwrap();
            let inverse =
                RationalFunction::from_expr_algebraic(&Expr::pow(a.clone(), -1).unwrap()).unwrap();
            assert_eq!(result.numerator(), std::slice::from_ref(&inverse));
            assert_eq!(result.denominator(), [RationalFunction::one(), inverse]);
            let expression = result.to_expr(&v).unwrap();
            assert_eq!(
                result.to_rational_function(&v).unwrap(),
                RationalFunction::from_expr_algebraic(&f).unwrap(),
            );
            for guard in f.domain_conditions() {
                assert!(expression.domain_conditions().contains(guard));
            }
            assert_eq!(
                result.to_expr(&Symbol::new("z")),
                Err(PadeError::VariableMismatch(v.clone()))
            );
        }
    }

    #[test]
    fn rejects_invalid_prefix_and_distinguishes_defect_from_degree_drop() {
        let invalid = BigRational::new_raw(BigInt::from(1), BigInt::from(0));
        assert_eq!(
            pade_from_rationals(&[invalid], 0, 0),
            Err(PadeError::InvalidRational { degree: 0 })
        );
        assert!(matches!(
            pade_from_rationals(&[], 0, 0),
            Err(PadeError::IncompletePrefix { .. })
        ));
        assert!(matches!(
            pade_from_rationals(&[], usize::MAX, 1),
            Err(PadeError::OrderLimit { .. })
        ));
        let prefix = [0, 1, 0, 0, 0]
            .map(|c| RationalFunction::from_rational(BigRational::from_integer(c.into())));
        for method in METHODS {
            assert_eq!(
                pade_from_coefficients(&prefix, 0, 1, method),
                Err(PadeError::NoRegularDenominator)
            );
            let result = pade_from_coefficients(&prefix, 1, 3, method).unwrap();
            assert_eq!(result.numerator(), &prefix[..2]);
            assert_eq!(result.denominator(), [RationalFunction::one()]);
        }
    }

    #[test]
    fn consecutive_pade_types_agree_across_small_binary_prefixes() {
        for m in 0..=3 {
            for n in 0..=3 {
                for mask in 0..(1 << (m + n + 1)) {
                    let prefix: Vec<_> = (0..=m + n)
                        .map(|k| {
                            if mask & (1 << k) == 0 {
                                RationalFunction::zero()
                            } else {
                                RationalFunction::one()
                            }
                        })
                        .collect();
                    assert_eq!(
                        pade_from_coefficients(&prefix, m, n, PadeMethod::LinearSystem),
                        pade_from_coefficients(&prefix, m, n, PadeMethod::ContinuedFraction),
                        "type [{m}/{n}], prefix bit pattern {mask:b}",
                    );
                }
            }
        }
    }

    #[test]
    fn symbolic_taylor_rejects_excessive_powers_before_expansion() {
        let v = Symbol::new("x");
        let sum = Expr::add([Expr::symbol(v.name()), Expr::symbol("a")]);
        let f = Expr::pow(sum, MAX_TAYLOR_SERIES_POWER_EXPONENT + 1).unwrap();
        assert!(matches!(
            pade_from_expr(&f, &v, 0, 0, PadeMethod::LinearSystem),
            Err(PadeError::Taylor(SeriesError::PowerLimitExceeded { .. }))
        ));
    }
}
