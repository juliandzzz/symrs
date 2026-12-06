//! Exact rational Taylor jets about explicit rational centers.

use std::collections::HashMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use thiserror::Error;

use crate::math::series::{SeriesError, TaylorSeriesStatistics, taylor_series};
use crate::{DomainCondition, Expr, ExprError, ExprView, Symbol, free_symbols, substitute};

/// Maximum truncation order for a rational Taylor expansion at a point.
pub const MAX_RATIONAL_TAYLOR_POINT_ORDER: usize = 128;

/// Maximum distinct expression nodes, including source-domain operands.
pub const MAX_RATIONAL_TAYLOR_POINT_EXPRESSION_NODES: usize = 128;

/// Maximum absolute integer power accepted by this point-expansion wrapper.
pub const MAX_RATIONAL_TAYLOR_POINT_POWER_EXPONENT: u32 = 64;

/// Maximum input or point-evaluation rational numerator/denominator size.
pub const MAX_RATIONAL_TAYLOR_POINT_COEFFICIENT_BITS: u64 = 4096;

/// Maximum conservative coefficient-growth estimate for one computation.
pub const MAX_RATIONAL_TAYLOR_POINT_ESTIMATED_COEFFICIENT_BITS: u64 = 65_536;

/// Maximum estimated quadratic Taylor work units: nodes times (order + 1)^2.
pub const MAX_RATIONAL_TAYLOR_POINT_WORK_UNITS: usize = 2_200_000;

/// Errors from exact rational Taylor expansion at a rational point.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum RationalTaylorSeriesAtPointError {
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
    /// An input, center, or point-evaluation coefficient exceeds the bit bound.
    #[error("rational Taylor coefficient needs {requested} bits, exceeding maximum {maximum}")]
    CoefficientBitsExceeded { requested: u64, maximum: u64 },
    /// A conservative order/node/power growth estimate exceeds its bound.
    #[error(
        "estimated rational Taylor coefficient growth {estimated} bits exceeds maximum {maximum}"
    )]
    EstimatedCoefficientGrowthExceeded { estimated: u64, maximum: u64 },
    /// The deterministic work estimate exceeds its bound.
    #[error("rational Taylor work estimate {estimated} exceeds maximum {maximum}")]
    WorkLimitExceeded { estimated: usize, maximum: usize },
    /// Existing formal-series construction rejected the translated expression.
    #[error(transparent)]
    Series(#[from] SeriesError),
    /// The exact local-coordinate substitution failed.
    #[error(transparent)]
    Expression(#[from] ExprError),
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

    /// Work statistics reported by the existing zero-centered formal-series engine.
    pub fn statistics(&self) -> &TaylorSeriesStatistics {
        &self.statistics
    }
}

/// Computes the exact rational Taylor jet of a rational Expr at a rational center.
///
/// Supported input is the rational Expr grammar: rational constants, the one
/// expansion variable, addition, multiplication, and signed integer powers.
/// The implementation translates x to center + h and delegates coefficient
/// construction to the existing taylor_series engine. Source NonZero guards
/// are checked exactly at the center first; poles and removable source-domain
/// holes are both rejected as UndefinedAtCenter. Opaque predicates are not
/// guessed. Orders, input nodes, powers, coefficient sizes, estimated growth,
/// and quadratic work all have deterministic typed bounds.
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
    if order > MAX_RATIONAL_TAYLOR_POINT_ORDER {
        return Err(RationalTaylorSeriesAtPointError::OrderLimitExceeded {
            requested: order,
            maximum: MAX_RATIONAL_TAYLOR_POINT_ORDER,
        });
    }
    enforce_coefficient_bits(center, MAX_RATIONAL_TAYLOR_POINT_COEFFICIENT_BITS)?;

    let bounds = inspect_input(expression, variable)?;
    let work_units = bounds.node_count.saturating_mul(
        order
            .saturating_add(1)
            .saturating_mul(order.saturating_add(1)),
    );
    if work_units > MAX_RATIONAL_TAYLOR_POINT_WORK_UNITS {
        return Err(RationalTaylorSeriesAtPointError::WorkLimitExceeded {
            estimated: work_units,
            maximum: MAX_RATIONAL_TAYLOR_POINT_WORK_UNITS,
        });
    }
    let coefficient_bits = bounds
        .maximum_input_coefficient_bits
        .max(rational_bit_length(center));
    let estimated_growth = u64::try_from(bounds.node_count.saturating_add(1))
        .unwrap_or(u64::MAX)
        .saturating_mul(u64::from(bounds.maximum_power_exponent.max(1)))
        .saturating_mul(u64::try_from(order.saturating_add(1)).unwrap_or(u64::MAX))
        .saturating_mul(coefficient_bits);
    if estimated_growth > MAX_RATIONAL_TAYLOR_POINT_ESTIMATED_COEFFICIENT_BITS {
        return Err(
            RationalTaylorSeriesAtPointError::EstimatedCoefficientGrowthExceeded {
                estimated: estimated_growth,
                maximum: MAX_RATIONAL_TAYLOR_POINT_ESTIMATED_COEFFICIENT_BITS,
            },
        );
    }

    check_source_domain(expression, variable, center)?;
    evaluate_rational_expression(expression, variable, center)?;

    let variable_expression = Expr::symbol(variable.name());
    let local_coordinate = Expr::add([
        Expr::from_normalized_rational(center.clone()),
        variable_expression.clone(),
    ]);
    let translated = substitute(
        expression,
        &HashMap::from([(variable_expression, local_coordinate)]),
    )?;
    let local_series = taylor_series(&translated, variable, order)?;
    let actual_growth = local_series
        .statistics()
        .maximum_intermediate_coefficient_bits;
    if actual_growth > MAX_RATIONAL_TAYLOR_POINT_ESTIMATED_COEFFICIENT_BITS {
        return Err(
            RationalTaylorSeriesAtPointError::EstimatedCoefficientGrowthExceeded {
                estimated: actual_growth,
                maximum: MAX_RATIONAL_TAYLOR_POINT_ESTIMATED_COEFFICIENT_BITS,
            },
        );
    }

    Ok(RationalTaylorSeriesAtPoint {
        variable: variable.clone(),
        center: center.clone(),
        order,
        coefficients: local_series.coefficients().to_vec(),
        statistics: local_series.statistics().clone(),
    })
}

struct InputBounds {
    node_count: usize,
    maximum_input_coefficient_bits: u64,
    maximum_power_exponent: u32,
}

fn inspect_input(
    expression: &Expr,
    variable: &Symbol,
) -> Result<InputBounds, RationalTaylorSeriesAtPointError> {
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
        if &symbol != variable {
            return Err(RationalTaylorSeriesAtPointError::UnsupportedSymbol {
                symbol: symbol.name().to_owned(),
            });
        }
    }

    let mut maximum_input_coefficient_bits = 0;
    let mut maximum_power_exponent = 1;
    let mut validation_error = None;
    expression.visit_unique(|node| {
        if validation_error.is_some() {
            return;
        }
        match node.view() {
            ExprView::Rational(value) => {
                let bits = rational_bit_length(value);
                if bits > MAX_RATIONAL_TAYLOR_POINT_COEFFICIENT_BITS {
                    validation_error =
                        Some(RationalTaylorSeriesAtPointError::CoefficientBitsExceeded {
                            requested: bits,
                            maximum: MAX_RATIONAL_TAYLOR_POINT_COEFFICIENT_BITS,
                        });
                } else {
                    maximum_input_coefficient_bits = maximum_input_coefficient_bits.max(bits);
                }
            }
            ExprView::Pow { exponent, .. } => {
                let magnitude = exponent.abs().to_u32();
                if magnitude.is_none_or(|value| value > MAX_RATIONAL_TAYLOR_POINT_POWER_EXPONENT) {
                    validation_error = Some(RationalTaylorSeriesAtPointError::PowerLimitExceeded {
                        requested: exponent.clone(),
                        maximum: MAX_RATIONAL_TAYLOR_POINT_POWER_EXPONENT,
                    });
                } else if let Some(magnitude) = magnitude {
                    maximum_power_exponent = maximum_power_exponent.max(magnitude);
                }
            }
            ExprView::RationalPow { .. } => {
                validation_error = Some(RationalTaylorSeriesAtPointError::UnsupportedFunction {
                    function: "rational power".to_owned(),
                })
            }
            ExprView::Function { function, .. } => {
                validation_error = Some(RationalTaylorSeriesAtPointError::UnsupportedFunction {
                    function: function.name().to_owned(),
                });
            }
            ExprView::Symbol(_) | ExprView::Add(_) | ExprView::Mul(_) => {}
        }
    });
    if let Some(error) = validation_error {
        return Err(error);
    }
    Ok(InputBounds {
        node_count,
        maximum_input_coefficient_bits,
        maximum_power_exponent,
    })
}

fn check_source_domain(
    expression: &Expr,
    variable: &Symbol,
    center: &BigRational,
) -> Result<(), RationalTaylorSeriesAtPointError> {
    for condition in expression.domain_conditions() {
        match condition {
            DomainCondition::NonZero(argument) => {
                if evaluate_rational_expression(argument, variable, center)?.is_zero() {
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

fn evaluate_rational_expression(
    expression: &Expr,
    variable: &Symbol,
    center: &BigRational,
) -> Result<BigRational, RationalTaylorSeriesAtPointError> {
    match expression.view() {
        ExprView::Rational(value) => checked_rational(value.clone()),
        ExprView::Symbol(symbol) if symbol == variable => checked_rational(center.clone()),
        ExprView::Symbol(symbol) => Err(RationalTaylorSeriesAtPointError::UnsupportedSymbol {
            symbol: symbol.name().to_owned(),
        }),
        ExprView::Add(terms) => {
            let mut sum = BigRational::zero();
            for term in terms {
                sum =
                    checked_rational(sum + evaluate_rational_expression(term, variable, center)?)?;
            }
            Ok(sum)
        }
        ExprView::Mul(factors) => {
            let mut product = BigRational::one();
            for factor in factors {
                product = checked_rational(
                    product * evaluate_rational_expression(factor, variable, center)?,
                )?;
            }
            Ok(product)
        }
        ExprView::Pow { base, exponent } => {
            let base_value = evaluate_rational_expression(base, variable, center)?;
            let magnitude = exponent.abs().to_u32().ok_or_else(|| {
                RationalTaylorSeriesAtPointError::PowerLimitExceeded {
                    requested: exponent.clone(),
                    maximum: MAX_RATIONAL_TAYLOR_POINT_POWER_EXPONENT,
                }
            })?;
            if magnitude > MAX_RATIONAL_TAYLOR_POINT_POWER_EXPONENT {
                return Err(RationalTaylorSeriesAtPointError::PowerLimitExceeded {
                    requested: exponent.clone(),
                    maximum: MAX_RATIONAL_TAYLOR_POINT_POWER_EXPONENT,
                });
            }
            if exponent.is_negative() && base_value.is_zero() {
                return Err(undefined_at_center(center));
            }
            let powered = rational_power(&base_value, magnitude)?;
            if exponent.is_negative() {
                checked_rational(BigRational::new(
                    powered.denom().clone(),
                    powered.numer().clone(),
                ))
            } else {
                Ok(powered)
            }
        }
        ExprView::RationalPow { .. } => {
            Err(RationalTaylorSeriesAtPointError::UnsupportedFunction {
                function: "rational power".to_owned(),
            })
        }
        ExprView::Function { function, .. } => {
            Err(RationalTaylorSeriesAtPointError::UnsupportedFunction {
                function: function.name().to_owned(),
            })
        }
    }
}

fn rational_power(
    base: &BigRational,
    mut exponent: u32,
) -> Result<BigRational, RationalTaylorSeriesAtPointError> {
    let mut result = BigRational::one();
    let mut factor = base.clone();
    while exponent > 0 {
        if exponent & 1 == 1 {
            result = checked_rational(result * &factor)?;
        }
        exponent >>= 1;
        if exponent > 0 {
            factor = checked_rational(&factor * &factor)?;
        }
    }
    Ok(result)
}

fn checked_rational(value: BigRational) -> Result<BigRational, RationalTaylorSeriesAtPointError> {
    enforce_coefficient_bits(&value, MAX_RATIONAL_TAYLOR_POINT_COEFFICIENT_BITS)?;
    Ok(value)
}

fn enforce_coefficient_bits(
    value: &BigRational,
    maximum: u64,
) -> Result<(), RationalTaylorSeriesAtPointError> {
    let bits = rational_bit_length(value);
    if bits > maximum {
        return Err(RationalTaylorSeriesAtPointError::CoefficientBitsExceeded {
            requested: bits,
            maximum,
        });
    }
    Ok(())
}

fn rational_bit_length(value: &BigRational) -> u64 {
    value.numer().bits().max(value.denom().bits())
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
        MAX_RATIONAL_TAYLOR_POINT_COEFFICIENT_BITS, MAX_RATIONAL_TAYLOR_POINT_EXPRESSION_NODES,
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

        let many_terms = Expr::add(
            (1..=MAX_RATIONAL_TAYLOR_POINT_EXPRESSION_NODES + 1)
                .map(|degree| power(x.clone(), degree as i64)),
        );
        assert!(matches!(
            rational_taylor_series_at_point(&many_terms, &variable, &BigRational::zero(), 3),
            Err(RationalTaylorSeriesAtPointError::ExpressionNodeLimitExceeded { .. })
        ));

        let oversized_coefficient =
            Expr::integer(BigInt::one() << MAX_RATIONAL_TAYLOR_POINT_COEFFICIENT_BITS);
        assert!(matches!(
            rational_taylor_series_at_point(
                &oversized_coefficient,
                &variable,
                &BigRational::zero(),
                0,
            ),
            Err(RationalTaylorSeriesAtPointError::CoefficientBitsExceeded { .. })
        ));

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
