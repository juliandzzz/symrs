//! Exact rational Taylor jets about explicit rational centers.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, Zero};
use thiserror::Error;

use super::series::{
    MAX_TAYLOR_SERIES_ORDER, MAX_TAYLOR_SERIES_POWER_EXPONENT, SeriesError, TaylorSeries,
    TaylorSeriesStatistics, taylor_series_with_center,
};
use crate::{DomainCondition, Expr, ExprView, Symbol, free_symbols};

/// Maximum truncation order for a rational Taylor expansion at a point.
pub const MAX_RATIONAL_TAYLOR_POINT_ORDER: usize = MAX_TAYLOR_SERIES_ORDER;

/// Maximum distinct expression nodes, including source-domain operands.
pub const MAX_RATIONAL_TAYLOR_POINT_EXPRESSION_NODES: usize = usize::MAX / size_of::<Expr>();

/// Maximum absolute integer power accepted by this point-expansion wrapper.
pub const MAX_RATIONAL_TAYLOR_POINT_POWER_EXPONENT: u32 = MAX_TAYLOR_SERIES_POWER_EXPONENT;

/// Width of the bit-count representation used by the rational backend.
pub const MAX_RATIONAL_TAYLOR_POINT_COEFFICIENT_BITS: u64 = u64::MAX;

/// Intermediate sizes are measured by the same counter as input sizes.
pub const MAX_RATIONAL_TAYLOR_POINT_ESTIMATED_COEFFICIENT_BITS: u64 =
    MAX_RATIONAL_TAYLOR_POINT_COEFFICIENT_BITS;

/// Addressable coefficient slots across all memoized Taylor vectors.
pub const MAX_RATIONAL_TAYLOR_POINT_WORK_UNITS: usize = usize::MAX / size_of::<BigRational>();

/// Errors from exact rational Taylor expansion at a rational point.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum RationalTaylorSeriesAtPointError {
    /// Computation interrupted by the caller or a deadline.
    #[error(transparent)]
    Cancelled(#[from] crate::Cancelled),
    /// The expression contains a symbol other than the expansion variable.
    #[error("symbol {symbol} is not the rational expansion variable")]
    UnsupportedSymbol { symbol: String },
    /// Rational Taylor expansion does not evaluate function applications.
    #[error("rational point expansion does not support function {function}")]
    UnsupportedFunction { function: String },
    /// An opaque domain predicate could not be established at the center.
    #[error("cannot certify source domain predicate {predicate} at the expansion point")]
    UnresolvedDomainPredicate { predicate: String },
    /// The source expression is undefined at the requested center, including poles.
    #[error("source expression is undefined at expansion center {center}")]
    UndefinedAtCenter { center: Box<BigRational> },
    /// The requested order exceeds the local wrapper's documented bound.
    #[error("rational Taylor order {requested} exceeds maximum {maximum}")]
    OrderLimitExceeded { requested: usize, maximum: usize },
    /// The expression DAG exceeds the documented node cap.
    #[error("rational Taylor input has {requested} nodes, exceeding maximum {maximum}")]
    ExpressionNodeLimitExceeded { requested: usize, maximum: usize },
    /// An integer power exceeds the documented exponent bound.
    #[error("rational Taylor power exponent {requested} exceeds maximum {maximum}")]
    PowerLimitExceeded { requested: BigInt, maximum: u32 },
    /// The deterministic work estimate exceeds its bound.
    #[error("rational Taylor work estimate {estimated} exceeds maximum {maximum}")]
    WorkLimitExceeded { estimated: usize, maximum: usize },
    /// Formal-series construction rejected the expression.
    #[error(transparent)]
    Series(#[from] SeriesError),
}

/// Exact coefficients of a rational expression's formal Taylor jet at a rational point.
///
/// The coefficient at degree j multiplies (x - center)^j. The stored vector
/// represents an element of Q[h]/(h^(order + 1)), with h = x - center; it is
/// a truncated formal series, not an equality with the source expression.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RationalTaylorSeriesAtPoint {
    variable: Symbol,
    center: BigRational,
    order: usize,
    coefficients: Vec<BigRational>,
    statistics: TaylorSeriesStatistics,
}

impl RationalTaylorSeriesAtPoint {
    /// The original variable x in powers of x - center.
    pub fn variable(&self) -> &Symbol {
        &self.variable
    }

    /// The exact rational expansion center.
    pub fn center(&self) -> &BigRational {
        &self.center
    }

    /// Highest retained degree; the omitted terms start at degree order + 1.
    pub fn order(&self) -> usize {
        self.order
    }

    /// Exact coefficients indexed from degree zero through order.
    pub fn coefficients(&self) -> &[BigRational] {
        &self.coefficients
    }

    /// Exact coefficient at degree j, or None when j exceeds the retained order.
    pub fn coefficient(&self, degree: usize) -> Option<&BigRational> {
        self.coefficients.get(degree)
    }

    /// Work statistics reported by the formal-series engine.
    pub fn statistics(&self) -> &TaylorSeriesStatistics {
        &self.statistics
    }
}

/// Computes the exact rational Taylor jet of a rational Expr at a rational center.
///
/// Supported input is the rational Expr grammar: rational constants, the one
/// expansion variable, addition, multiplication, and signed integer powers.
/// The coefficient engine expands the variable as center + h. Source NonZero guards
/// are checked exactly at the center first; poles and removable source-domain
/// holes are both rejected as UndefinedAtCenter. Opaque predicates are not
/// guessed. Signed powers and dense storage must be representable.
///
/// The result encodes only the formal truncation modulo (x-center)^(order+1).
/// It supplies no convergence radius, pointwise equality claim, or remainder
/// bound. Function applications such as exp, sin, cos, and log are outside this
/// rational-only extension and remain available only through taylor_series at 0.
pub fn rational_taylor_series_at_point(
    expression: &Expr,
    variable: &Symbol,
    center: &BigRational,
    order: usize,
) -> Result<RationalTaylorSeriesAtPoint, RationalTaylorSeriesAtPointError> {
    crate::check_cancelled()?;
    if order > MAX_RATIONAL_TAYLOR_POINT_ORDER {
        return Err(RationalTaylorSeriesAtPointError::OrderLimitExceeded {
            requested: order,
            maximum: MAX_RATIONAL_TAYLOR_POINT_ORDER,
        });
    }
    inspect_input(expression, variable)?;
    let estimated = (order + 1).checked_mul(expression.node_count()).ok_or(
        RationalTaylorSeriesAtPointError::WorkLimitExceeded {
            estimated: usize::MAX,
            maximum: MAX_RATIONAL_TAYLOR_POINT_WORK_UNITS,
        },
    )?;
    if estimated > MAX_RATIONAL_TAYLOR_POINT_WORK_UNITS {
        return Err(RationalTaylorSeriesAtPointError::WorkLimitExceeded {
            estimated,
            maximum: MAX_RATIONAL_TAYLOR_POINT_WORK_UNITS,
        });
    }
    check_source_domain(expression, variable, center)?;
    let (coefficients, statistics) =
        expand_rational(expression, variable, center, order)?.into_coefficients_and_statistics();
    Ok(RationalTaylorSeriesAtPoint {
        variable: variable.clone(),
        center: center.clone(),
        order,
        coefficients,
        statistics,
    })
}

fn inspect_input(
    expression: &Expr,
    variable: &Symbol,
) -> Result<(), RationalTaylorSeriesAtPointError> {
    let node_count = expression.node_count();
    if node_count > MAX_RATIONAL_TAYLOR_POINT_EXPRESSION_NODES {
        return Err(
            RationalTaylorSeriesAtPointError::ExpressionNodeLimitExceeded {
                requested: node_count,
                maximum: MAX_RATIONAL_TAYLOR_POINT_EXPRESSION_NODES,
            },
        );
    }
    for symbol in free_symbols(expression) {
        crate::check_cancelled()?;
        if &symbol != variable {
            return Err(RationalTaylorSeriesAtPointError::UnsupportedSymbol {
                symbol: symbol.name().to_owned(),
            });
        }
    }

    for node in expression.subexprs() {
        crate::check_cancelled()?;
        match node.view() {
            ExprView::Pow { exponent, .. }
                if exponent.abs() > BigInt::from(MAX_RATIONAL_TAYLOR_POINT_POWER_EXPONENT) =>
            {
                return Err(RationalTaylorSeriesAtPointError::PowerLimitExceeded {
                    requested: exponent.clone(),
                    maximum: MAX_RATIONAL_TAYLOR_POINT_POWER_EXPONENT,
                });
            }
            ExprView::RationalPow { .. } => {
                return Err(RationalTaylorSeriesAtPointError::UnsupportedFunction {
                    function: "rational power".to_owned(),
                });
            }
            ExprView::Function { function, .. } => {
                return Err(RationalTaylorSeriesAtPointError::UnsupportedFunction {
                    function: function.name().to_owned(),
                });
            }
            _ => {}
        }
    }
    Ok(())
}

fn check_source_domain(
    expression: &Expr,
    variable: &Symbol,
    center: &BigRational,
) -> Result<(), RationalTaylorSeriesAtPointError> {
    for condition in expression.domain_conditions() {
        crate::check_cancelled()?;
        match condition {
            DomainCondition::NonZero(argument) => {
                inspect_input(argument, variable)?;
                let constant = expand_rational(argument, variable, center, 0)?;
                if constant.coefficients()[0].is_zero() {
                    return Err(undefined_at_center(center));
                }
            }
            DomainCondition::Predicate { name, .. } => {
                return Err(
                    RationalTaylorSeriesAtPointError::UnresolvedDomainPredicate {
                        predicate: name.to_string(),
                    },
                );
            }
        }
    }
    Ok(())
}

fn expand_rational(
    expression: &Expr,
    variable: &Symbol,
    center: &BigRational,
    order: usize,
) -> Result<TaylorSeries, RationalTaylorSeriesAtPointError> {
    taylor_series_with_center(expression, variable, center.clone(), order).map_err(|error| {
        match error {
            SeriesError::NonInvertibleConstantTerm { .. } => undefined_at_center(center),
            SeriesError::Cancelled(cause) => cause.into(),
            error => error.into(),
        }
    })
}

fn undefined_at_center(center: &BigRational) -> RationalTaylorSeriesAtPointError {
    RationalTaylorSeriesAtPointError::UndefinedAtCenter {
        center: Box::new(center.clone()),
    }
}

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;
    use num_rational::BigRational;
    use num_traits::{One, Zero};

    use crate::{DomainCondition, Expr, Symbol};

    use super::{
        MAX_RATIONAL_TAYLOR_POINT_ORDER, MAX_RATIONAL_TAYLOR_POINT_POWER_EXPONENT,
        RationalTaylorSeriesAtPointError, rational_taylor_series_at_point,
    };

    fn rational(numerator: i64, denominator: i64) -> BigRational {
        BigRational::new(BigInt::from(numerator), BigInt::from(denominator))
    }

    fn power(base: Expr, exponent: i64) -> Expr {
        Expr::pow(base, exponent).expect("test power is representable")
    }

    fn quotient(numerator: Expr, denominator: Expr) -> Expr {
        Expr::mul([numerator, power(denominator, -1)])
    }

    fn point_probe_cases() -> Vec<(&'static str, Expr, BigRational, usize)> {
        let x = Expr::symbol("x");
        vec![
            (
                "polynomial_half",
                Expr::add([
                    power(x.clone(), 3),
                    Expr::mul([Expr::integer(-2), x.clone()]),
                    Expr::integer(5),
                ]),
                rational(1, 2),
                4,
            ),
            (
                "rational_half",
                quotient(
                    Expr::add([
                        power(x.clone(), 2),
                        Expr::mul([Expr::integer(2), x.clone()]),
                        Expr::integer(3),
                    ]),
                    Expr::add([Expr::mul([Expr::integer(2), x.clone()]), Expr::integer(1)]),
                ),
                rational(1, 2),
                6,
            ),
            (
                "shifted_reciprocal",
                quotient(Expr::integer(1), Expr::add([x, Expr::integer(-1)])),
                rational(2, 1),
                6,
            ),
        ]
    }

    #[test]
    fn polynomial_expands_about_a_nonzero_rational_point() {
        let (name, expression, center, order) = point_probe_cases().remove(0);
        assert_eq!(name, "polynomial_half");
        let series =
            rational_taylor_series_at_point(&expression, &Symbol::new("x"), &center, order)
                .unwrap();
        assert_eq!(series.center(), &rational(1, 2));
        assert_eq!(series.order(), 4);
        assert_eq!(
            series.coefficients(),
            &[
                rational(33, 8),
                rational(-5, 4),
                rational(3, 2),
                rational(1, 1),
                rational(0, 1),
            ]
        );
    }

    #[test]
    fn rational_function_coefficients_match_known_closed_form() {
        let (_, expression, center, order) = point_probe_cases().remove(1);
        let series =
            rational_taylor_series_at_point(&expression, &Symbol::new("x"), &center, order)
                .unwrap();
        assert_eq!(
            series.coefficients(),
            &[
                rational(17, 8),
                rational(-5, 8),
                rational(9, 8),
                rational(-9, 8),
                rational(9, 8),
                rational(-9, 8),
                rational(9, 8),
            ]
        );
        assert_eq!(series.coefficient(7), None);
    }

    #[test]
    fn shifted_negative_power_is_expanded_and_poles_or_holes_are_rejected() {
        let (_, expression, center, order) = point_probe_cases().remove(2);
        let series =
            rational_taylor_series_at_point(&expression, &Symbol::new("x"), &center, order)
                .unwrap();
        assert_eq!(
            series.coefficients(),
            &[
                rational(1, 1),
                rational(-1, 1),
                rational(1, 1),
                rational(-1, 1),
                rational(1, 1),
                rational(-1, 1),
                rational(1, 1),
            ]
        );

        let x = Expr::symbol("x");
        let pole = quotient(Expr::integer(1), Expr::add([x.clone(), Expr::integer(-1)]));
        assert!(matches!(
            rational_taylor_series_at_point(&pole, &Symbol::new("x"), &rational(1, 1), 3),
            Err(RationalTaylorSeriesAtPointError::UndefinedAtCenter { .. })
        ));

        let removable_value = Expr::mul([x.clone(), power(x.clone(), -1)]);
        assert!(matches!(
            rational_taylor_series_at_point(
                &removable_value,
                &Symbol::new("x"),
                &BigRational::zero(),
                3,
            ),
            Err(RationalTaylorSeriesAtPointError::UndefinedAtCenter { .. })
        ));
    }

    #[test]
    fn explicit_order_and_resource_bounds_are_typed() {
        let x = Expr::symbol("x");
        let variable = Symbol::new("x");
        let high_order = rational_taylor_series_at_point(
            &power(x.clone(), 513),
            &variable,
            &BigRational::zero(),
            1025,
        )
        .unwrap();
        assert_eq!(high_order.coefficient(513), Some(&BigRational::one()));
        assert_eq!(high_order.coefficient(1025), Some(&BigRational::zero()));
        assert!(matches!(
            rational_taylor_series_at_point(
                &x,
                &variable,
                &BigRational::zero(),
                MAX_RATIONAL_TAYLOR_POINT_ORDER + 1,
            ),
            Err(RationalTaylorSeriesAtPointError::OrderLimitExceeded { .. })
        ));

        let excessive_power = power(
            Expr::add([x.clone(), Expr::integer(1)]),
            i64::from(MAX_RATIONAL_TAYLOR_POINT_POWER_EXPONENT) + 1,
        );
        assert!(matches!(
            rational_taylor_series_at_point(&excessive_power, &variable, &BigRational::zero(), 3,),
            Err(RationalTaylorSeriesAtPointError::PowerLimitExceeded { .. })
        ));

        let many_terms = Expr::add((1..=129).map(|degree| power(x.clone(), degree as i64)));
        let series =
            rational_taylor_series_at_point(&many_terms, &variable, &BigRational::zero(), 3)
                .unwrap();
        assert_eq!(series.coefficient(3), Some(&BigRational::one()));
        let large = BigInt::one() << 65_537usize;
        let series = rational_taylor_series_at_point(
            &Expr::integer(large.clone()),
            &variable,
            &BigRational::zero(),
            0,
        )
        .unwrap();
        assert_eq!(
            series.coefficient(0),
            Some(&BigRational::from_integer(large))
        );
        let opaque_guard = x.with_domain_condition(DomainCondition::predicate(
            "test::unresolved",
            [Expr::symbol("x")],
        ));
        assert!(matches!(
            rational_taylor_series_at_point(&opaque_guard, &variable, &BigRational::one(), 2,),
            Err(RationalTaylorSeriesAtPointError::UnresolvedDomainPredicate { .. })
        ));
    }

    #[test]
    fn sympy_probe_emits_exact_coefficients_from_the_public_api() {
        if std::env::var_os("SYMRS_TAYLOR_POINT_SYMPY_PROBE").is_none() {
            return;
        }
        for (name, expression, center, order) in point_probe_cases() {
            let series =
                rational_taylor_series_at_point(&expression, &Symbol::new("x"), &center, order)
                    .expect("the differential probe expression has a regular rational center");
            let coefficients = series
                .coefficients()
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(",");
            println!("TAYLOR_POINT\t{name}\t{}\t{coefficients}", series.order());
        }
    }
}
