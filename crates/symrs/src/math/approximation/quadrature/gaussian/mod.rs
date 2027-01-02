//! Gaussian quadrature rules for classical measures and prescribed endpoints.

mod matrix;
mod measure;

use std::cmp::Ordering;

use num_rational::BigRational;
use num_traits::{ToPrimitive, Zero};
use symrs_algebra::high_precision::{BinaryPrecision, HighPrecisionReal};

use crate::{Expr, ExprError};

pub use measure::{GaussianFamily, GaussianRuleError, RadauEndpoint};
use measure::{Measure, exact, integer, rational};

/// A quadrature rule with exact symbolic nodes and weights.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExactGaussianRule {
    degree: usize,
    points: Vec<(Expr, Expr)>,
}

impl ExactGaussianRule {
    /// The highest polynomial degree integrated exactly by this rule.
    pub const fn degree_of_exactness(&self) -> usize {
        self.degree
    }

    /// The `(node, weight)` pairs in ascending node order.
    pub fn nodes_and_weights(&self) -> &[(Expr, Expr)] {
        &self.points
    }
}

/// A rounded approximation to a Gaussian quadrature rule.
#[derive(Clone, Debug, PartialEq)]
pub struct NumericalGaussianRule<T> {
    degree: usize,
    points: Vec<(T, T)>,
}

impl<T> NumericalGaussianRule<T> {
    /// The degree of exactness of the mathematical rule before rounding.
    pub const fn degree_of_exactness(&self) -> usize {
        self.degree
    }

    /// The `(node, weight)` pairs in ascending node order.
    pub fn nodes_and_weights(&self) -> &[(T, T)] {
        &self.points
    }

    /// Takes ownership of the ordered pairs, e.g. to transform a rule in place.
    pub fn into_nodes_and_weights(self) -> Vec<(T, T)> {
        self.points
    }
}

/// Constructs an exact rule for order one or two, or order three for a symmetric measure
/// with symmetric endpoint constraints. Some Jacobi weights contain symbolic Gamma factors.
///
/// # Errors
/// Rejects invalid orders or parameters, unsupported exact orders, or rejected expression terms.
/// Jacobi parameter numerators and denominators must each fit in 256 bits,
/// and `alpha + beta + 1` must be at most 16384.
pub fn gaussian_rule_exact(
    family: &GaussianFamily,
    order: usize,
) -> Result<ExactGaussianRule, GaussianRuleError> {
    let measure = Measure::new(family, order)?;
    let symmetric_three = order == 3 && measure.is_symmetric();
    if order > 2 && !symmetric_three {
        return Err(GaussianRuleError::UnsupportedExactOrder { order });
    }

    let mass = measure.exact_mass()?;
    let coefficients = measure.coefficients();
    let [(d0, _), rest @ ..] = coefficients.as_slice() else {
        unreachable!("validated order is positive");
    };
    let points = match rest {
        [] => vec![(exact(d0.clone()), mass)],
        [(d1, b1)] => exact_two(d0, d1, b1, mass)?,
        [(_, b1), (_, b2)] if symmetric_three => {
            let sum = b1 + b2;
            let radius = sqrt(sum.clone())?;
            let outer = Expr::mul([mass.clone(), exact(b1 / (integer(2) * &sum))]);
            let middle = Expr::mul([mass, exact(b2 / sum)]);
            vec![
                (negate(radius.clone()), outer.clone()),
                (Expr::integer(0), middle),
                (radius, outer),
            ]
        }
        _ => unreachable!("unsupported exact order rejected above"),
    };
    Ok(ExactGaussianRule {
        degree: measure.degree(),
        points,
    })
}

/// Constructs a numerical rule with the requested fixed binary fractional precision.
///
/// The Golub–Welsch tridiagonal eigenproblem and weights use working guard bits
/// where the backend permits. The result is not certified or necessarily correctly rounded.
///
/// # Errors
/// Rejects orders outside `1..=128` (`2..=128` for Lobatto), invalid Jacobi exponents
/// or components larger than 256 bits, insufficient output precision, and numeric limits.
pub fn gaussian_rule(
    family: &GaussianFamily,
    order: usize,
    precision: BinaryPrecision,
) -> Result<NumericalGaussianRule<HighPrecisionReal>, GaussianRuleError> {
    numerical_rule(family, order, precision, |node, weight| {
        Ok((
            node.with_precision(precision)?,
            HighPrecisionReal::from_rational(&weight, precision)?,
        ))
    })
}

/// Constructs a numerical rule in binary64. Legendre rules use Newton iteration
/// and reflection in O(n²) time and O(n) space, without a fixed order limit.
/// Other families use the order limits and extended precision of [`gaussian_rule`].
///
/// # Errors
/// Rejects invalid orders or parameters, allocation failures, cancellation, and
/// results that cannot represent distinct nodes and positive weights in binary64.
pub fn gaussian_rule_f64(
    family: &GaussianFamily,
    order: usize,
) -> Result<NumericalGaussianRule<f64>, GaussianRuleError> {
    if matches!(family, GaussianFamily::Legendre) {
        return legendre_rule_f64(order);
    }
    let precision = BinaryPrecision::new(f64::MANTISSA_DIGITS)?;
    numerical_rule(family, order, precision, |node, weight| {
        let finite = |value: Option<f64>| {
            value
                .filter(|x| x.is_finite())
                .ok_or(GaussianRuleError::InsufficientPrecision)
        };
        Ok((finite(node.to_f64())?, finite(weight.to_f64())?))
    })
}

fn legendre_rule_f64(order: usize) -> Result<NumericalGaussianRule<f64>, GaussianRuleError> {
    symrs_core::check_cancelled()?;
    if order == 0 {
        return Err(GaussianRuleError::InvalidOrder {
            order,
            minimum: 1,
            maximum: isize::MAX as usize / size_of::<(f64, f64)>(),
        });
    }
    let mut points = Vec::new();
    points
        .try_reserve_exact(order)
        .map_err(|_| GaussianRuleError::NodeStorage)?;
    let mut lower = -1.0;
    for i in 0..order.div_ceil(2) {
        symrs_core::check_cancelled()?;
        let center = i == order / 2;
        let x = if center {
            0.0
        } else {
            -legendre_root(order, i)?
        };
        let (_, derivative) = legendre_value_and_derivative(order, x)?;
        let weight = 2.0 / ((1.0 - x) * (1.0 + x) * derivative * derivative);
        if x <= lower || (!center && x >= 0.0) || !weight.is_finite() || weight <= 0.0 {
            return Err(GaussianRuleError::InsufficientPrecision);
        }
        points.push((x, weight));
        lower = x;
    }
    for i in (0..order / 2).rev() {
        let (x, weight) = points[i];
        points.push((-x, weight));
    }
    Ok(NumericalGaussianRule {
        degree: 2 * order - 1,
        points,
    })
}

fn legendre_root(order: usize, index: usize) -> Result<f64, GaussianRuleError> {
    let theta = std::f64::consts::PI * (index as f64 + 0.75) / (order as f64 + 0.5);
    let mut x = theta.cos();
    let mut previous_step = f64::INFINITY;
    loop {
        let (value, derivative) = legendre_value_and_derivative(order, x)?;
        let step = value / derivative;
        x -= step;
        if step.abs() <= 4.0 * f64::EPSILON {
            return Ok(x);
        }
        if !step.is_finite() || step.abs() >= previous_step {
            return Err(GaussianRuleError::InsufficientPrecision);
        }
        previous_step = step.abs();
    }
}

fn legendre_value_and_derivative(order: usize, x: f64) -> Result<(f64, f64), GaussianRuleError> {
    let (mut previous, mut current) = (1.0, x);
    for k in 2..=order {
        if k.is_multiple_of(1024) {
            symrs_core::check_cancelled()?;
        }
        let k = k as f64;
        (previous, current) = (
            current,
            ((2.0 * k - 1.0) * x * current - (k - 1.0) * previous) / k,
        );
    }
    let derivative = order as f64 * (previous - x * current) / ((1.0 - x) * (1.0 + x));
    Ok((current, derivative))
}

fn numerical_rule<T: Ordinate>(
    family: &GaussianFamily,
    order: usize,
    precision: BinaryPrecision,
    convert: impl Fn(HighPrecisionReal, BigRational) -> Result<(T, T), GaussianRuleError>,
) -> Result<NumericalGaussianRule<T>, GaussianRuleError> {
    let measure = Measure::new(family, order)?;
    let points = matrix::golub_welsch(&measure, precision)?
        .into_iter()
        .map(|(node, weight)| convert(node, weight))
        .collect::<Result<Vec<_>, _>>()?;
    let (left, right) = measure.support();
    for (index, (node, weight)) in points.iter().enumerate() {
        if weight.compare_integer(0) != Ordering::Greater
            || (index > 0 && node.compare(&points[index - 1].0) != Ordering::Greater)
            || (measure.fixed_node(index).is_none()
                && (left.is_some_and(|x| node.compare_integer(x) != Ordering::Greater)
                    || right.is_some_and(|x| node.compare_integer(x) != Ordering::Less)))
        {
            return Err(GaussianRuleError::InsufficientPrecision);
        }
    }
    Ok(NumericalGaussianRule {
        degree: measure.degree(),
        points,
    })
}

// Check the public representation only after rounding, with binary64 using numerical ordering.
trait Ordinate {
    fn compare(&self, other: &Self) -> Ordering;
    fn compare_integer(&self, other: i32) -> Ordering;
}

impl Ordinate for f64 {
    fn compare(&self, other: &Self) -> Ordering {
        self.partial_cmp(other)
            .expect("converted ordinates are finite")
    }

    fn compare_integer(&self, other: i32) -> Ordering {
        self.compare(&f64::from(other))
    }
}

impl Ordinate for HighPrecisionReal {
    fn compare(&self, other: &Self) -> Ordering {
        self.compare(other)
            .expect("output ordinates have the same precision")
    }

    fn compare_integer(&self, other: i32) -> Ordering {
        self.to_rational().cmp(&integer(other))
    }
}

fn exact_two(
    d0: &BigRational,
    d1: &BigRational,
    b1: &BigRational,
    mass: Expr,
) -> Result<Vec<(Expr, Expr)>, GaussianRuleError> {
    let mean = (d0 + d1) / integer(2);
    let delta = (d0 - d1) / integer(2);
    let squared_radius = &delta * &delta + b1;
    let radius = sqrt(squared_radius.clone())?;
    let shift = if delta.is_zero() {
        Expr::integer(0)
    } else {
        Expr::mul([exact(delta), sqrt(squared_radius.recip())?])
    };
    let half_mass = Expr::mul([mass, exact(rational(1, 2))]);
    Ok(vec![
        (
            Expr::add([exact(mean.clone()), negate(radius.clone())]),
            Expr::mul([
                half_mass.clone(),
                Expr::add([Expr::integer(1), negate(shift.clone())]),
            ]),
        ),
        (
            Expr::add([exact(mean), radius]),
            Expr::mul([half_mass, Expr::add([Expr::integer(1), shift])]),
        ),
    ])
}

fn sqrt(value: BigRational) -> Result<Expr, ExprError> {
    Expr::pow_rational(exact(value), rational(1, 2))
}

fn negate(value: Expr) -> Expr {
    Expr::mul([Expr::integer(-1), value])
}

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;
    use num_traits::{Signed, ToPrimitive};
    use symrs_core::{ExactConstant, ExprView};

    use super::*;

    fn families() -> [GaussianFamily; 7] {
        [
            GaussianFamily::Legendre,
            GaussianFamily::Jacobi {
                alpha: integer(1),
                beta: integer(2),
            },
            GaussianFamily::Laguerre,
            GaussianFamily::Hermite,
            GaussianFamily::Lobatto,
            GaussianFamily::Radau(RadauEndpoint::Left),
            GaussianFamily::Radau(RadauEndpoint::Right),
        ]
    }

    fn legendre_moment(degree: u32) -> BigRational {
        if degree.is_multiple_of(2) {
            rational(2, i32::try_from(degree + 1).unwrap())
        } else {
            integer(0)
        }
    }

    fn factorial(n: u32) -> BigInt {
        (1..=n).map(BigInt::from).product()
    }

    fn exact_moment(family: &GaussianFamily, degree: u32) -> Expr {
        match family {
            GaussianFamily::Jacobi { .. } => exact(
                legendre_moment(degree) + legendre_moment(degree + 1)
                    - legendre_moment(degree + 2)
                    - legendre_moment(degree + 3),
            ),
            GaussianFamily::Laguerre => Expr::integer(factorial(degree)),
            GaussianFamily::Hermite if degree.is_multiple_of(2) => {
                let half = degree / 2;
                Expr::mul([
                    Expr::pow_rational(Expr::exact_constant(ExactConstant::Pi), rational(1, 2))
                        .unwrap(),
                    exact(BigRational::new(
                        factorial(degree),
                        BigInt::from(4).pow(half) * factorial(half),
                    )),
                ])
            }
            GaussianFamily::Hermite => Expr::integer(0),
            _ => exact(legendre_moment(degree)),
        }
    }

    fn evaluate(expression: &Expr, precision: BinaryPrecision) -> BigRational {
        // The general evaluator does not lower ExprView::RationalPow or establish
        // the positivity of Pi for its source guards. All radicals here have known-positive bases.
        fn value(expression: &Expr, precision: BinaryPrecision) -> HighPrecisionReal {
            match expression.view() {
                ExprView::Rational(r) => HighPrecisionReal::from_rational(r, precision).unwrap(),
                ExprView::Add(terms) => terms
                    .iter()
                    .fold(HighPrecisionReal::zero(precision), |acc, term| {
                        acc.checked_add(&value(term, precision)).unwrap()
                    }),
                ExprView::Mul(factors) => factors
                    .iter()
                    .fold(HighPrecisionReal::one(precision), |acc, factor| {
                        acc.checked_mul(&value(factor, precision)).unwrap()
                    }),
                ExprView::RationalPow { base, exponent } => {
                    assert_eq!(*exponent, rational(1, 2));
                    value(base, precision).sqrt().unwrap()
                }
                ExprView::Function { function, args } => {
                    assert_eq!(function.name(), "Pi");
                    assert!(args.is_empty());
                    HighPrecisionReal::pi(precision).unwrap()
                }
                other => panic!("unexpected exact-rule term: {other:?}"),
            }
        }
        value(expression, precision).to_rational()
    }

    #[test]
    fn exact_low_orders_integrate_all_monomials_through_their_claimed_degree() {
        let precision = BinaryPrecision::new(192).unwrap();
        let tolerance = BigRational::new(1.into(), BigInt::from(1) << 175);
        for family in families() {
            let orders: &[usize] = match family {
                GaussianFamily::Lobatto => &[2, 3],
                GaussianFamily::Legendre | GaussianFamily::Hermite => &[1, 2, 3],
                _ => &[1, 2],
            };
            for &order in orders {
                let rule = gaussian_rule_exact(&family, order).unwrap();
                assert_eq!(rule.nodes_and_weights().len(), order);
                let points = rule
                    .nodes_and_weights()
                    .iter()
                    .map(|(node, weight)| (evaluate(node, precision), evaluate(weight, precision)))
                    .collect::<Vec<_>>();
                for degree in 0..=rule.degree_of_exactness() as u32 {
                    let actual = points
                        .iter()
                        .map(|(x, w)| w * x.pow(i32::try_from(degree).unwrap()))
                        .sum::<BigRational>();
                    let expected = evaluate(&exact_moment(&family, degree), precision);
                    assert!(
                        (actual - expected).abs() <= tolerance,
                        "{family:?}, n={order}, degree={degree}"
                    );
                }
            }
        }
    }

    #[test]
    fn symbolic_rules_retain_exact_rational_and_radical_forms() {
        let lobatto = gaussian_rule_exact(&GaussianFamily::Lobatto, 3).unwrap();
        assert_eq!(
            lobatto.nodes_and_weights(),
            &[
                (Expr::integer(-1), exact(rational(1, 3))),
                (Expr::integer(0), exact(rational(4, 3))),
                (Expr::integer(1), exact(rational(1, 3))),
            ]
        );
        let legendre = gaussian_rule_exact(&GaussianFamily::Legendre, 2).unwrap();
        assert_eq!(
            legendre.nodes_and_weights()[1],
            (sqrt(rational(1, 3)).unwrap(), Expr::integer(1))
        );
        let radau = gaussian_rule_exact(&GaussianFamily::Radau(RadauEndpoint::Right), 2).unwrap();
        assert_eq!(
            radau.nodes_and_weights(),
            &[
                (exact(rational(-1, 3)), exact(rational(3, 2))),
                (Expr::integer(1), exact(rational(1, 2)))
            ]
        );
    }

    #[test]
    fn binary64_rules_have_classical_degrees_of_exactness() {
        let expected_degrees = [11, 11, 11, 11, 9, 10, 10];
        let reference_precision = BinaryPrecision::new(96).unwrap();
        for (family, exact_degree) in families().into_iter().zip(expected_degrees) {
            let rule = gaussian_rule_f64(&family, 6).unwrap();
            assert_eq!(rule.degree_of_exactness(), exact_degree);
            assert_eq!(rule.nodes_and_weights().len(), 6);
            for degree in 0..=exact_degree as u32 {
                let actual: f64 = rule
                    .nodes_and_weights()
                    .iter()
                    .map(|(x, w)| w * x.powi(i32::try_from(degree).unwrap()))
                    .sum();
                let expected = evaluate(&exact_moment(&family, degree), reference_precision)
                    .to_f64()
                    .unwrap();
                assert!(
                    (actual - expected).abs() <= 2e-12 * expected.abs().max(1.0),
                    "{family:?}, degree={degree}: {actual} != {expected}"
                );
            }
        }
    }

    #[test]
    fn binary64_legendre_preserves_symmetry_and_moments_at_large_orders() {
        for order in [1, 130, 257, 512] {
            let rule = gaussian_rule_f64(&GaussianFamily::Legendre, order).unwrap();
            assert_eq!(rule.degree_of_exactness(), 2 * order - 1);
            let points = rule.nodes_and_weights();
            assert_eq!(points.len(), order);
            assert!(points.windows(2).all(|pair| pair[0].0 < pair[1].0));
            for (&(x, w), &(opposite, weight)) in points.iter().zip(points.iter().rev()) {
                assert!(x.abs() < 1.0 && w > 0.0);
                assert_eq!((-opposite, weight), (x, w));
            }
            for degree in [0, i32::try_from(2 * order - 2).unwrap()] {
                let moment: f64 = points.iter().map(|(x, w)| w * x.powi(degree)).sum();
                assert!((moment - 2.0 / f64::from(degree + 1)).abs() < 2e-13);
            }
        }
    }

    #[test]
    fn binary64_legendre_rejects_invalid_storage_and_honors_cancellation() {
        let rule = |order| gaussian_rule_f64(&GaussianFamily::Legendre, order);
        assert!(matches!(
            rule(0),
            Err(GaussianRuleError::InvalidOrder { .. })
        ));
        assert_eq!(rule(usize::MAX), Err(GaussianRuleError::NodeStorage));
        let token = symrs_core::CancellationToken::new();
        token.cancel();
        assert!(matches!(
            symrs_core::with_cancellation(&token, || rule(257)),
            Err(GaussianRuleError::Cancelled(_))
        ));
    }

    #[test]
    fn high_precision_jacobi_handles_fractional_masses_and_removable_singularities() {
        let precision = BinaryPrecision::new(160).unwrap();
        let tolerance = BigRational::new(1.into(), BigInt::from(1) << 147);
        let pi = HighPrecisionReal::pi(precision).unwrap().to_rational();
        for (alpha, asymmetric) in [(rational(-1, 2), false), (rational(1, 2), true)] {
            let family = GaussianFamily::Jacobi {
                alpha,
                beta: rational(-1, 2),
            };
            let rule = gaussian_rule(&family, 6, precision).unwrap();
            for degree in 0..=11 {
                let actual = rule
                    .nodes_and_weights()
                    .iter()
                    .map(|(x, w)| {
                        assert_eq!(x.precision(), precision);
                        assert_eq!(w.precision(), precision);
                        w.to_rational() * x.to_rational().pow(degree)
                    })
                    .sum::<BigRational>();
                let even_degree = degree + degree % 2;
                let expected = if degree % 2 == 1 && !asymmetric {
                    integer(0)
                } else {
                    let n = u32::try_from(even_degree).unwrap();
                    let gamma_ratio = BigRational::new(
                        factorial(n),
                        BigInt::from(4).pow(n / 2) * factorial(n / 2).pow(2),
                    );
                    let sign = if degree % 2 == 1 { -1 } else { 1 };
                    integer(sign) * &pi * gamma_ratio
                };
                assert!((actual - expected).abs() <= tolerance, "degree {degree}");
            }
        }
    }

    #[test]
    fn binary64_retains_laguerre_weights_below_its_absolute_machine_epsilon() {
        let rule = gaussian_rule_f64(&GaussianFamily::Laguerre, 32).unwrap();
        let (_, tail_weight) = rule.nodes_and_weights().last().unwrap();
        assert!(*tail_weight > 0.0 && *tail_weight < 1e-40);
        let sum: f64 = rule
            .nodes_and_weights()
            .iter()
            .map(|(_, weight)| weight)
            .sum();
        assert!((sum - 1.0).abs() < 1e-14);
        let moment: f64 = rule
            .nodes_and_weights()
            .iter()
            .map(|(node, weight)| node.powi(63) * weight)
            .sum();
        assert!((moment / factorial(63).to_f64().unwrap() - 1.0).abs() < 1e-13);
    }

    #[test]
    fn narrow_jacobi_endpoint_gaps_require_explicitly_higher_output_precision() {
        let gap = BigRational::new(1.into(), BigInt::from(1) << 120);
        let alpha = &gap - integer(1);
        let family = GaussianFamily::Jacobi {
            alpha: alpha.clone(),
            beta: alpha,
        };
        assert_eq!(
            gaussian_rule_f64(&family, 2),
            Err(GaussianRuleError::InsufficientPrecision),
        );
        let high = gaussian_rule(&family, 2, BinaryPrecision::new(192).unwrap()).unwrap();
        let node = high.nodes_and_weights()[1].0.to_rational();
        let expected_square = (integer(1) + integer(2) * gap).recip();
        let tolerance = BigRational::new(1.into(), BigInt::from(1) << 185);
        assert!(node < integer(1));
        assert!((node.pow(2) - expected_square).abs() <= tolerance);
    }

    #[test]
    fn invalid_inputs_and_unrepresentable_outputs_have_typed_errors() {
        let precision = BinaryPrecision::new(53).unwrap();
        assert!(matches!(
            gaussian_rule_f64(&GaussianFamily::Lobatto, 1),
            Err(GaussianRuleError::InvalidOrder { minimum: 2, .. })
        ));
        assert!(matches!(
            gaussian_rule_exact(&GaussianFamily::Laguerre, 3),
            Err(GaussianRuleError::UnsupportedExactOrder { order: 3 })
        ));
        assert_eq!(
            gaussian_rule_f64(
                &GaussianFamily::Jacobi {
                    alpha: integer(-1),
                    beta: integer(0)
                },
                2
            ),
            Err(GaussianRuleError::InvalidJacobiParameters)
        );
        assert_eq!(
            gaussian_rule_f64(
                &GaussianFamily::Jacobi {
                    alpha: BigRational::new_raw(1.into(), 0.into()),
                    beta: integer(0)
                },
                2
            ),
            Err(GaussianRuleError::InvalidJacobiParameters)
        );
        assert_eq!(
            gaussian_rule_f64(
                &GaussianFamily::Jacobi {
                    alpha: BigRational::from_integer(BigInt::from(1) << 256),
                    beta: integer(0)
                },
                2
            ),
            Err(GaussianRuleError::JacobiParameterLimit)
        );
        assert_eq!(
            gaussian_rule_exact(
                &GaussianFamily::Jacobi {
                    alpha: integer(16_384),
                    beta: integer(0)
                },
                2
            ),
            Err(GaussianRuleError::ExactJacobiScaleLimit),
        );
        assert_eq!(
            gaussian_rule(&GaussianFamily::Laguerre, 32, precision),
            Err(GaussianRuleError::InsufficientPrecision)
        );
    }
}
