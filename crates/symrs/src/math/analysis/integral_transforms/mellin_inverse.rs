use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use symrs_algebra::{
    FactorizationOutcome, GaussianRational, Polynomial, RationalFunction, UniPolynomial,
    factor_univariate_polynomial,
};

use crate::math::{PredicateDecision, complex_re};
use crate::{Assumptions, DomainCondition, Expr, ExprView, Predicate, Symbol};

use super::super::heaviside;
use super::{
    ConvergenceStrip, affine, at_or_above, condition_depends_on, constant_factor, gamma,
    half_strip, neg, positive, positive_power, power_parts, product_factors, reciprocal, sign,
    unary,
};

const MAX_RATIONAL_DEGREE: usize = 64;

/// Inverts a supported Mellin transform on `x > 0`.
///
/// Gamma products use their natural strip. For proper rational functions over
/// the rationals with poles in Q(i), the default contour is to the right of
/// all poles and excluded values. A rational expression alone does not determine
/// its inverse: use [`inverse_mellin_transform_with_strip`] to choose another
/// strip. Values at jump discontinuities use the symmetric Heaviside convention.
pub fn inverse_mellin_transform(expr: &Expr, s: &Symbol, x: &Symbol) -> Option<Expr> {
    inverse(expr, s, x, None)
}

/// Inverts a supported Mellin transform on an explicitly selected open strip.
///
/// The supplied strip must be within the natural strip of a Gamma product. A
/// rational pole must lie outside the open strip; its side determines the
/// support of the corresponding inverse term. Endpoint poles are allowed.
pub fn inverse_mellin_transform_with_strip(
    expr: &Expr,
    s: &Symbol,
    x: &Symbol,
    strip: &ConvergenceStrip,
) -> Option<Expr> {
    inverse(expr, s, x, Some(strip))
}

fn inverse(expr: &Expr, s: &Symbol, x: &Symbol, strip: Option<&ConvergenceStrip>) -> Option<Expr> {
    if s == x
        || expr.contains_symbol(x)
        || strip.is_some_and(|strip| {
            strip
                .lower_bound()
                .into_iter()
                .chain(strip.upper_bound())
                .any(|bound| bound.free_symbols_iter().any(|sym| sym == s || sym == x))
        })
    {
        return None;
    }
    let facts = Assumptions::new();
    let mut parameters = Vec::new();
    let mut restrictions = Vec::new();
    for condition in expr.domain_conditions() {
        if condition_depends_on(condition, s) {
            let DomainCondition::NonZero(value) = condition else {
                return None;
            };
            restrictions.push(value);
        } else {
            if facts.decide_domain_condition(condition) == PredicateDecision::False {
                return None;
            }
            parameters.push(condition.clone());
        }
    }
    let x = Expr::symbol(x.name());
    let (constant, dependent) = constant_factor(expr, s);
    let result = if restrictions.is_empty()
        && let Some((result, natural)) = gamma_product(&dependent, s, x.clone(), &facts)
    {
        if strip.is_some_and(|strip| !natural.contains_strip(strip)) {
            return None;
        }
        result
    } else {
        for restriction in restrictions {
            let value = bounded_rational(restriction, s)?;
            for polynomial in [value.numerator(), value.denominator()] {
                for (pole, _) in rational_poles(polynomial, s)? {
                    pole_side(pole.real_part(), strip, &facts)?;
                }
            }
        }
        if expr.as_rational().is_some_and(Zero::is_zero) {
            Expr::integer(0)
        } else {
            rational_inverse(&dependent, s, x, strip, &facts)?
        }
    };
    Some(Expr::mul([constant, result]).with_conditions(parameters))
}

fn gamma_product(
    expr: &Expr,
    s: &Symbol,
    x: Expr,
    facts: &Assumptions,
) -> Option<(Expr, ConvergenceStrip)> {
    let mut gammas = Vec::new();
    let mut scale = Vec::new();
    let mut constant = Vec::new();
    for factor in product_factors(expr) {
        if let Some(argument) = gamma_argument(factor) {
            gammas.push(affine(argument, s)?);
        } else {
            let (base, exponent) = power_parts(factor)?;
            if let Some(argument) = gamma_argument(base) {
                if exponent.as_rational() != Some(&BigRational::from_integer(2.into())) {
                    return None;
                }
                let gamma = affine(argument, s)?;
                gammas.extend([gamma.clone(), gamma]);
            } else {
                if base.contains_symbol(s) || !positive(base, facts) {
                    return None;
                }
                let (slope, intercept) = affine(&exponent, s)?;
                if sign(&slope, facts).is_none() && !slope.as_rational().is_some_and(Zero::is_zero)
                {
                    return None;
                }
                scale.push(positive_power(base.clone(), slope));
                constant.push(positive_power(base.clone(), intercept));
            }
        }
    }
    let mut y = Vec::with_capacity(scale.len() + 1);
    y.push(x);
    y.extend(scale.into_iter().map(reciprocal));
    let y = Expr::mul(y);
    let (value, strip) = match gammas.as_slice() {
        [(slope, offset)] => {
            let (weight, inv_slope, strip) = gamma_strip(slope, offset, facts)?;
            let t = positive_power(y, inv_slope);
            (
                Expr::mul([
                    weight,
                    positive_power(t.clone(), offset.clone()),
                    Expr::apply("exp", [neg(t)]),
                ]),
                strip,
            )
        }
        [(left_slope, left_offset), (right_slope, right_offset)] => gamma_pair(
            (left_slope, left_offset),
            (right_slope, right_offset),
            y,
            facts,
        )?,
        _ => return None,
    };
    constant.push(value);
    Some((Expr::mul(constant), strip))
}

fn gamma_pair(
    (first_slope, first_offset): (&Expr, &Expr),
    (second_slope, second_offset): (&Expr, &Expr),
    y: Expr,
    facts: &Assumptions,
) -> Option<(Expr, ConvergenceStrip)> {
    let (weight, inv_slope, first_strip) = gamma_strip(first_slope, first_offset, facts)?;
    let (_, _, second_strip) = gamma_strip(second_slope, second_offset, facts)?;
    let sum = Expr::add([first_offset.clone(), second_offset.clone()]);
    let t = positive_power(y, inv_slope);
    let value = if equal(first_slope, second_slope, facts) {
        let half = Expr::from_normalized_rational(BigRational::new(1.into(), 2.into()));
        let order = Expr::add([first_offset.clone(), neg(second_offset.clone())]);
        let argument = Expr::mul([Expr::integer(2), positive_power(t.clone(), half.clone())]);
        Expr::mul([
            Expr::integer(2),
            positive_power(t, Expr::mul([half, sum])),
            Expr::apply("BesselK", [order, argument]),
        ])
    } else if equal(first_slope, &neg(second_slope.clone()), facts) {
        if !positive(&complex_re(&sum, Some(facts)), facts) {
            return None;
        }
        Expr::mul([
            gamma(sum.clone()),
            positive_power(t.clone(), first_offset.clone()),
            positive_power(Expr::add([Expr::integer(1), t]), neg(sum)),
        ])
    } else {
        return None;
    };
    Some((
        Expr::mul([weight, value]),
        first_strip.intersect(second_strip, facts)?,
    ))
}

fn gamma_argument(expr: &Expr) -> Option<&Expr> {
    let (head, arg) = unary(expr)?;
    matches!(head, "Gamma" | "gamma").then_some(arg)
}

fn gamma_strip(
    slope: &Expr,
    offset: &Expr,
    facts: &Assumptions,
) -> Option<(Expr, Expr, ConvergenceStrip)> {
    let slope_positive = sign(slope, facts)?;
    let inv_slope = reciprocal(slope.clone());
    let weight = if slope_positive {
        inv_slope.clone()
    } else {
        neg(inv_slope.clone())
    };
    let bound = Expr::mul([neg(inv_slope.clone()), complex_re(offset, Some(facts))]);
    Some((weight, inv_slope, half_strip(bound, slope_positive)))
}

fn equal(left: &Expr, right: &Expr, facts: &Assumptions) -> bool {
    facts.decide(&Predicate::equal(left.clone(), right.clone())) == PredicateDecision::True
}

fn rational_inverse(
    expr: &Expr,
    s: &Symbol,
    x: Expr,
    strip: Option<&ConvergenceStrip>,
    facts: &Assumptions,
) -> Option<Expr> {
    let rational = bounded_rational(expr, s)?;
    if rational.is_zero() {
        return Some(Expr::integer(0));
    }
    let numerator = dense(rational.numerator(), s)?;
    let denominator = dense(rational.denominator(), s)?;
    if numerator.degree() >= denominator.degree() {
        return None;
    }
    let log_x = neg(Expr::apply("log", [x.clone()]));
    let cutoff = Expr::add([Expr::integer(1), neg(x.clone())]);
    let mut terms = Vec::new();
    for (pole, multiplicity) in rational_poles(rational.denominator(), s)? {
        let real_pole = Expr::from_normalized_rational(-pole.real_part());
        let right = pole_side(pole.real_part(), strip, facts)?;
        let support = if right {
            heaviside(cutoff.clone())
        } else {
            neg(heaviside(neg(cutoff.clone())))
        };
        let coefficients = quotient_series(&numerator, &denominator, &pole, multiplicity);
        let mut factorial = BigInt::one();
        let envelope = Expr::mul([support, positive_power(x.clone(), real_pole)]);
        let polynomial = Expr::add(coefficients.into_iter().rev().enumerate().map(
            |(degree, coefficient)| {
                let term = real_residue_term(&coefficient, &pole, &log_x, &factorial);
                factorial *= degree + 1;
                if degree == 0 {
                    term
                } else {
                    Expr::mul([
                        term,
                        Expr::pow(log_x.clone(), degree).expect("positive log power"),
                    ])
                }
            },
        ));
        terms.push(Expr::mul([envelope, polynomial]));
    }
    Some(Expr::add(terms))
}

fn real_residue_term(
    coefficient: &GaussianRational,
    pole: &GaussianRational,
    log_x: &Expr,
    factorial: &BigInt,
) -> Expr {
    if pole.is_real() {
        return Expr::from_normalized_rational(coefficient.real_part() / factorial);
    }
    let angle = Expr::mul([
        Expr::from_normalized_rational(pole.imaginary_part().clone()),
        log_x.clone(),
    ]);
    // Sum conjugate terms: 2 Re((a + ib) exp(i angle)).
    let twice_real =
        Expr::from_normalized_rational((coefficient.real_part() * BigInt::from(2)) / factorial);
    let minus_twice_imaginary = Expr::from_normalized_rational(
        (coefficient.imaginary_part() * BigInt::from(-2)) / factorial,
    );
    Expr::add([
        Expr::mul([twice_real, Expr::apply("cos", [angle.clone()])]),
        Expr::mul([minus_twice_imaginary, Expr::apply("sin", [angle])]),
    ])
}

fn bounded_rational(expr: &Expr, s: &Symbol) -> Option<RationalFunction> {
    fn degrees(expr: &Expr, s: &Symbol, remaining: &mut usize) -> Option<(usize, usize)> {
        *remaining = remaining.checked_sub(1)?;
        let (num, den) = match expr.view() {
            ExprView::Rational(_) => (0, 0),
            ExprView::Symbol(symbol) if symbol == s => (1, 0),
            ExprView::Add(terms) => terms.iter().try_fold((0, 0), |(n, d), term| {
                let (u, v) = degrees(term, s, remaining)?;
                Some(((n + v).max(u + d), d + v))
            })?,
            ExprView::Mul(factors) => factors.iter().try_fold((0, 0), |(n, d), term| {
                let (u, v) = degrees(term, s, remaining)?;
                Some((n + u, d + v))
            })?,
            ExprView::Pow { base, exponent } => {
                let (n, d) = degrees(base, s, remaining)?;
                let magnitude = exponent
                    .abs()
                    .to_usize()
                    .filter(|n| *n <= MAX_RATIONAL_DEGREE)?;
                if exponent.is_negative() {
                    (d * magnitude, n * magnitude)
                } else {
                    (n * magnitude, d * magnitude)
                }
            }
            _ => return None,
        };
        (num.max(den) <= MAX_RATIONAL_DEGREE).then_some((num, den))
    }
    degrees(expr, s, &mut 512)?;
    RationalFunction::from_expr_algebraic(expr).ok()
}

fn dense(polynomial: &Polynomial, s: &Symbol) -> Option<UniPolynomial> {
    UniPolynomial::from_polynomial(polynomial, s, MAX_RATIONAL_DEGREE).ok()
}

/// Returns all real poles and the positive-imaginary member of each conjugate pair.
fn rational_poles(polynomial: &Polynomial, s: &Symbol) -> Option<Vec<(GaussianRational, usize)>> {
    let FactorizationOutcome::Complete(factorization) =
        factor_univariate_polynomial(polynomial).ok()?
    else {
        return None;
    };
    factorization
        .factors()
        .iter()
        .map(|factor| {
            let polynomial = dense(factor.polynomial(), s)?;
            let pole = match polynomial.degree() {
                Some(1) => gaussian_real(-polynomial.coefficient(0)),
                Some(2) => {
                    let center = -polynomial.coefficient(1) / BigInt::from(2);
                    let imaginary_squared = polynomial.coefficient(0) - &center * &center;
                    if !imaginary_squared.is_positive() {
                        return None;
                    }
                    let (num, den) = (
                        imaginary_squared.numer().sqrt(),
                        imaginary_squared.denom().sqrt(),
                    );
                    if &num * &num != *imaginary_squared.numer()
                        || &den * &den != *imaginary_squared.denom()
                    {
                        return None;
                    }
                    GaussianRational::new(center, BigRational::new(num, den))
                        .expect("normalized pole")
                }
                _ => return None,
            };
            Some((pole, factor.multiplicity() as usize))
        })
        .collect()
}

fn pole_side(
    pole: &BigRational,
    strip: Option<&ConvergenceStrip>,
    facts: &Assumptions,
) -> Option<bool> {
    let Some(strip) = strip else {
        return Some(true);
    };
    let pole = Expr::from_normalized_rational(pole.clone());
    if strip
        .lower_bound()
        .is_some_and(|bound| at_or_above(bound, &pole, facts))
    {
        Some(true)
    } else if strip
        .upper_bound()
        .is_some_and(|bound| at_or_above(&pole, bound, facts))
    {
        Some(false)
    } else {
        None
    }
}

fn quotient_series(
    numerator: &UniPolynomial,
    denominator: &UniPolynomial,
    pole: &GaussianRational,
    order: usize,
) -> Vec<GaussianRational> {
    let numerator = taylor_coefficients(numerator.clone(), pole, 0, order);
    // A multiplicity-m zero contributes exactly m zero Taylor coefficients.
    let denominator = taylor_coefficients(denominator.clone(), pole, order, order);
    let mut coefficients = Vec::with_capacity(order);
    for (j, value) in numerator.into_iter().enumerate() {
        let convolution = denominator[1..=j]
            .iter()
            .zip(coefficients.iter().rev())
            .fold(
                GaussianRational::zero(),
                |sum, (a, b): (&GaussianRational, &GaussianRational)| sum + a.clone() * b.clone(),
            );
        coefficients.push(
            (value - convolution)
                .try_div(&denominator[0])
                .expect("exact pole multiplicity"),
        );
    }
    coefficients
}

fn taylor_coefficients(
    mut polynomial: UniPolynomial,
    pole: &GaussianRational,
    start: usize,
    count: usize,
) -> Vec<GaussianRational> {
    let mut factorial = BigInt::one();
    for n in 0..start {
        polynomial = polynomial.derivative();
        factorial *= n + 1;
    }
    (start..start + count)
        .map(|degree| {
            let value = if let Some(real) = pole.as_rational() {
                gaussian_real(polynomial.evaluate(real) / &factorial)
            } else {
                let value = polynomial
                    .degree()
                    .map_or_else(GaussianRational::zero, |n| {
                        (0..=n).rev().fold(GaussianRational::zero(), |sum, i| {
                            sum * pole.clone() + gaussian_real(polynomial.coefficient(i))
                        })
                    });
                value
                    .try_div(&GaussianRational::from_integer(factorial.clone()))
                    .expect("factorials are nonzero")
            };
            polynomial = polynomial.derivative();
            factorial *= degree + 1;
            value
        })
        .collect()
}

fn gaussian_real(value: BigRational) -> GaussianRational {
    GaussianRational::from_rational(value).expect("normalized rational")
}
