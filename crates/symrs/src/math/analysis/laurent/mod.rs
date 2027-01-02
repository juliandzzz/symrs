mod algebraic;
mod data;
mod evaluator;
mod germ;
mod powers;
mod puiseux;
mod symbolic;
#[cfg(test)]
mod symbolic_tests;

use std::collections::{BTreeMap, HashMap};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use thiserror::Error;

use crate::math::{MAX_TAYLOR_SERIES_ORDER, REAL_POSITIVE_DOMAIN_PREDICATE, SeriesError};
use crate::traversal::substitute_symbols;
use crate::{DomainCondition, Expr, ExprError, ExprView, Symbol};

pub use algebraic::{AlgebraicSeriesError, algebraic_puiseux_branches};
use evaluator::LaurentEvaluator;
pub use puiseux::puiseux_power_series;
pub use symbolic::{
    SymbolicSeries, SymbolicSeriesError, puiseux_series_at, symbolic_laurent_series,
    symbolic_taylor_series,
};

/// Largest dense recurrence order with an i32 first omitted exponent.
pub const MAX_LAURENT_SERIES_ORDER: usize = if MAX_TAYLOR_SERIES_ORDER < i32::MAX as usize {
    MAX_TAYLOR_SERIES_ORDER
} else {
    i32::MAX as usize - 1
};
/// Largest expression DAG evaluated by one Laurent-series request.
pub const MAX_LAURENT_EXPRESSION_NODES: usize = usize::MAX / size_of::<(Expr, data::LaurentData)>();
/// Upper bound from the address space for sparse coefficient payloads.
pub const MAX_LAURENT_SERIES_TERMS: usize = usize::MAX / size_of::<(i64, BigRational)>();
/// Magnitude of a signed exponent whose negation also fits in i32.
pub const MAX_LAURENT_EXPONENT_MAGNITUDE: i64 = i32::MAX as i64;

/// Error returned when a sound two-sided Laurent expansion cannot be certified.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum LaurentError {
    /// Computation interrupted by the caller or a deadline.
    #[error(transparent)]
    Cancelled(#[from] crate::Cancelled),
    /// An expression contains a symbol other than the expansion variable.
    #[error("symbol {symbol} is not a rational coefficient or the expansion variable")]
    UnsupportedSymbol { symbol: String },
    /// A function has no supported rule in the analytic grammar.
    #[error("no Laurent-series rule is defined for function {function}")]
    UnsupportedFunction { function: String },
    /// A supported Taylor recurrence rejected a constant term or function rule.
    #[error(transparent)]
    Taylor(#[from] SeriesError),
    /// A function of a pole is not in the supported meromorphic grammar.
    #[error(
        "{function} of a pole has an unsupported essential singularity (valuation {valuation})"
    )]
    UnsupportedEssentialSingularity { function: String, valuation: i32 },
    /// The real logarithm of a vanishing or unbounded argument is unsupported.
    #[error("logarithmic singularity is unsupported (argument valuation {valuation:?})")]
    UnsupportedLogarithmicSingularity { valuation: Option<i32> },
    /// The requested retained order exceeds the documented maximum.
    #[error("Laurent-series order {requested} exceeds the supported maximum {maximum}")]
    OrderLimitExceeded { requested: usize, maximum: usize },
    /// An integer power exceeds the existing exact recurrence bound.
    #[error("absolute power exponent {requested} exceeds the supported maximum {maximum}")]
    PowerLimitExceeded { requested: BigInt, maximum: u32 },
    /// The source expression DAG exceeds the deterministic node bound.
    #[error("expression has {requested} nodes; Laurent expansion supports at most {maximum}")]
    ExpressionLimitExceeded { requested: usize, maximum: usize },
    /// A resulting Laurent exponent exceeds the supported magnitude.
    #[error("Laurent exponent {requested} exceeds the supported magnitude {maximum}")]
    ExponentLimitExceeded { requested: i64, maximum: i64 },
    /// A sparse intermediate exceeds the deterministic coefficient-count bound.
    #[error("intermediate Laurent expansion exceeds the {maximum}-term limit")]
    TermLimitExceeded { maximum: usize },
    /// A downstream recurrence needs more coefficients than its input certifies.
    #[error(
        "need coefficients through exponent {requested}, but expansion is known only through {maximum}"
    )]
    InsufficientExpansionOrder { requested: i32, maximum: i32 },
    /// No nonzero coefficient was found before the finite recurrence limit.
    #[error("could not determine a nonzero leading coefficient through exponent {through}")]
    LeadingTermUndetermined { through: i32 },
    /// A source restriction is not known to hold on both sides near zero.
    #[error(
        "cannot certify source-domain condition on a two-sided punctured neighborhood: {condition}"
    )]
    UncertifiedDomainCondition { condition: String },
    /// A source predicate has no local real semantics known to this feature.
    #[error("unsupported source-domain predicate {name}")]
    UnsupportedDomainPredicate { name: String },
    /// The common ramification scale exceeds the expansion budget.
    #[error("Puiseux ramification scale exceeds the supported maximum {maximum}")]
    RamificationLimitExceeded { maximum: usize },
    /// The input to the Puiseux power expansion was not a fractional power.
    #[error("expected an expression with a fractional power for Puiseux expansion")]
    ExpectedRationalPower,
    /// An even root has a negative radicand on both sides, or a zero base is inverted.
    #[error("rational power has no real branch near zero")]
    NoRealPowerBranch,
    /// A nested power would require algebraic (not rational) Laurent coefficients.
    #[error("the leading coefficient of a nested rational power is not rational")]
    NonRationalPowerCoefficient,
    /// The reciprocal coordinate change could not preserve the source expression.
    #[error(transparent)]
    Expression(#[from] ExprError),
}

/// Domain certified for every successful Laurent expansion.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LaurentDomain {
    /// The source is defined for all real x with 0 < |x| < delta for some delta.
    BothSidesPuncturedNeighborhood,
}

/// Exact sparse coefficients of a convergent Laurent expansion through order.
///
/// Absent exponents between lowest_exponent and order have coefficient zero.
/// The omitted tail is O(x^(order + 1)) as x tends to zero from either side.
/// The existence, but not the size, of a two-sided puncture radius is certified.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LaurentSeries {
    variable: Symbol,
    order: usize,
    lowest_exponent: i32,
    coefficients: BTreeMap<i32, BigRational>,
    source_domain_conditions: Vec<DomainCondition>,
    function_domain_conditions: Vec<DomainCondition>,
    domain_conditions: Vec<DomainCondition>,
}

impl LaurentSeries {
    /// Nonzero exact coefficients indexed by signed exponent.
    pub fn coefficients(&self) -> &BTreeMap<i32, BigRational> {
        &self.coefficients
    }

    /// Coefficient in the represented interval; sparse omissions are zero.
    pub fn coefficient(&self, exponent: i32) -> Option<BigRational> {
        if exponent < self.lowest_exponent || exponent > self.order as i32 {
            return None;
        }
        Some(
            self.coefficients
                .get(&exponent)
                .cloned()
                .unwrap_or_else(BigRational::zero),
        )
    }

    /// Largest exponent retained in the expansion.
    pub fn order(&self) -> usize {
        self.order
    }
    /// Lowest represented exponent; this can have a zero coefficient after cancellation.
    pub fn lowest_exponent(&self) -> i32 {
        self.lowest_exponent
    }
    /// Power in the certified remainder statement O(x^remainder_order()).
    pub fn remainder_order(&self) -> usize {
        self.order + 1
    }
    /// Certified local real domain for this expansion.
    pub fn domain(&self) -> LaurentDomain {
        LaurentDomain::BothSidesPuncturedNeighborhood
    }
    /// Original restrictions attached to the input expression.
    pub fn source_domain_conditions(&self) -> &[DomainCondition] {
        &self.source_domain_conditions
    }
    /// Additional local conditions induced by supported real functions.
    pub fn function_domain_conditions(&self) -> &[DomainCondition] {
        &self.function_domain_conditions
    }
    /// Canonical union of source and function-domain requirements.
    pub fn domain_conditions(&self) -> &[DomainCondition] {
        &self.domain_conditions
    }

    /// Converts retained terms to an expression and reattaches all conditions.
    pub fn to_expr(&self) -> Expr {
        let variable = Expr::symbol(self.variable.name());
        let terms = self.coefficients.iter().map(|(&exponent, coefficient)| {
            let coefficient = Expr::from_normalized_rational(coefficient.clone());
            if exponent == 0 {
                coefficient
            } else {
                let power = Expr::pow(variable.clone(), BigInt::from(exponent))
                    .expect("a symbolic variable has defined integer powers");
                Expr::mul([coefficient, power])
            }
        });
        self.domain_conditions
            .iter()
            .cloned()
            .fold(Expr::add(terms), |expr, condition| {
                expr.with_domain_condition(condition)
            })
    }
}

/// Computes a sound Laurent expansion at zero through a nonnegative exponent.
///
/// Supported expressions are rational constants, the selected variable,
/// addition, multiplication, signed integer powers, nonvanishing rational powers
/// with rational constant terms, and the existing exp, sin, cos, and log Taylor
/// rules. Function arguments must be regular at zero; exp, sin, or cos of a pole
/// are rejected as essential singularities, while log of a zero or pole is
/// rejected as logarithmic. Negative powers require a determined nonzero
/// leading Laurent coefficient.
///
/// Successful results certify that inherited restrictions hold on both sides
/// for some unspecified puncture radius. Supported sign and nonzero conditions
/// are checked from exact local leading terms; arbitrary opaque predicates are
/// rejected. Coefficients are exact rationals and the omitted tail is
/// O(x^(order + 1)) on both sides. No convergence radius or error constant is
/// computed. The sparse grid uses signed exponents. Precision lost to poles
/// is recovered by extending the underlying recurrence by the missing order.
pub fn laurent_series(
    expression: &Expr,
    variable: &Symbol,
    order: usize,
) -> Result<LaurentSeries, LaurentError> {
    with_laurent_precision(expression, variable, order, |evaluator| {
        evaluator.evaluate_series(expression, order, expression.domain_conditions().to_vec())
    })
}

/// Computes an exact asymptotic expansion at zero through order.
///
/// The supported grammar, domain certification, resource bounds, and remainder
/// semantics are identical to laurent_series.
pub fn asymptotic_series(
    expression: &Expr,
    variable: &Symbol,
    order: usize,
) -> Result<LaurentSeries, LaurentError> {
    laurent_series(expression, variable, order)
}

/// Expands a rational Laurent germ (or the real logarithm of one) at positive infinity.
/// The polynomial powers are retained through `x^(-order)`; a logarithmic term
/// is kept separately. A logarithmic argument must be eventually positive.
pub fn series_at_positive_infinity(
    expression: &Expr,
    variable: &Symbol,
    order: usize,
) -> Result<Expr, LaurentError> {
    crate::check_cancelled()?;
    let x = Expr::symbol(variable.name());
    let inversion = HashMap::from([(variable.clone(), Expr::pow(x.clone(), -1)?)]);
    let germ = substitute_symbols(expression, &inversion, |name, args| {
        Ok(Expr::apply(name, args))
    })?;
    let (constant, log_degree, series) = match germ.view() {
        ExprView::Function {
            function,
            args: [argument],
        } if function.name() == "log" => {
            logarithmic_infinity_series(&germ, argument, variable, order)?
        }
        _ => (Expr::integer(0), 0, laurent_series(&germ, variable, order)?),
    };
    let log_x = Expr::apply("log", [x.clone()]);
    let mut terms = vec![constant, Expr::integer(log_degree) * log_x];
    for (&degree, coefficient) in series.coefficients() {
        crate::check_cancelled()?;
        terms.push(
            Expr::from_normalized_rational(coefficient.clone()) * Expr::pow(x.clone(), -degree)?,
        );
    }
    Ok(
        Expr::add(terms).with_conditions(expression.domain_conditions().iter().cloned().chain([
            DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [x]),
        ])),
    )
}

fn logarithmic_infinity_series(
    germ: &Expr,
    argument: &Expr,
    variable: &Symbol,
    order: usize,
) -> Result<(Expr, i64, LaurentSeries), LaurentError> {
    let positivity = DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [argument.clone()]);
    let (valuation, leading) = with_laurent_precision(germ, variable, order, |mut evaluator| {
        let data = evaluator.evaluate(argument)?;
        let Some((valuation, leading)) = data.valuation() else {
            return if data.exact() {
                Err(LaurentError::UncertifiedDomainCondition {
                    condition: argument.to_string(),
                })
            } else {
                Err(data.undetermined_leading_term())
            };
        };
        if !leading.is_positive() {
            return Err(LaurentError::UncertifiedDomainCondition {
                condition: argument.to_string(),
            });
        }
        let mut pending = germ
            .domain_conditions()
            .iter()
            .filter(|condition| **condition != positivity)
            .cloned()
            .collect();
        evaluator.verify_domain_conditions(&mut pending)?;
        Ok((valuation, leading))
    })?;
    let x = Expr::symbol(variable.name());
    let unit = Expr::mul([
        argument.clone(),
        Expr::from_normalized_rational(leading.recip()),
        Expr::pow(x, -valuation)?,
    ]);
    let correction = laurent_series(&Expr::apply("log", [unit]), variable, order)?;
    let constant = if leading.is_one() {
        Expr::integer(0)
    } else {
        Expr::apply("log", [Expr::from_normalized_rational(leading)])
    };
    Ok((constant, -valuation, correction))
}

// An exact identity has no first nonzero term. Reject it as a denominator
// rather than indefinitely extending a prefix of zeros.
fn zero_identity(expr: &Expr) -> bool {
    use crate::math::{TrigIdentityGoal, is_zero_expression, trig_identity};
    is_zero_expression(expr)
        || trig_identity(expr, TrigIdentityGoal::PythagoreanReduction)
            .is_ok_and(|result| result.expression.is_zero())
}

fn with_laurent_precision<T>(
    expression: &Expr,
    variable: &Symbol,
    order: usize,
    expand: impl Fn(LaurentEvaluator<'_>) -> Result<T, LaurentError>,
) -> Result<T, LaurentError> {
    crate::check_cancelled()?;
    if order > MAX_LAURENT_SERIES_ORDER {
        return Err(LaurentError::OrderLimitExceeded {
            requested: order,
            maximum: MAX_LAURENT_SERIES_ORDER,
        });
    }
    let nodes = expression.node_count();
    if nodes > MAX_LAURENT_EXPRESSION_NODES {
        return Err(LaurentError::ExpressionLimitExceeded {
            requested: nodes,
            maximum: MAX_LAURENT_EXPRESSION_NODES,
        });
    }

    // Grow only for an unknown valuation or a measured precision deficit.
    // Domain failures and actual singularities cannot improve with order.
    let mut recurrence_order = order.max(8);
    loop {
        crate::check_cancelled()?;
        let result = expand(LaurentEvaluator::new(variable, recurrence_order));
        let next = match &result {
            Err(LaurentError::InsufficientExpansionOrder { requested, maximum }) => {
                recurrence_order.saturating_add(requested.abs_diff(*maximum) as usize)
            }
            Err(LaurentError::LeadingTermUndetermined { .. }) => recurrence_order
                .saturating_mul(2)
                .min(MAX_LAURENT_SERIES_ORDER),
            _ => return result,
        };
        if next <= recurrence_order || next > MAX_LAURENT_SERIES_ORDER {
            return result;
        }
        recurrence_order = next;
    }
}

#[cfg(test)]
mod tests {
    use super::{
        LaurentDomain, LaurentError, MAX_LAURENT_SERIES_ORDER, laurent_series,
        puiseux_power_series, series_at_positive_infinity,
    };
    use crate::math::{REAL_POSITIVE_DOMAIN_PREDICATE, real_power};
    use crate::{DomainCondition, Expr, Symbol};
    use num_bigint::BigInt;
    use num_rational::BigRational;
    use num_traits::{One, Zero};

    fn q(a: i64, b: i64) -> BigRational {
        BigRational::new(BigInt::from(a), BigInt::from(b))
    }
    fn pow(x: Expr, n: i64) -> Expr {
        Expr::pow(x, n).expect("defined test power")
    }
    fn c(s: &super::LaurentSeries, n: i32) -> BigRational {
        s.coefficient(n).expect("represented exponent")
    }

    #[test]
    fn poles_removable_quotients_and_two_sided_domains() {
        let x = Expr::symbol("x");
        let v = Symbol::new("x");
        let inv = laurent_series(&pow(x.clone(), -1), &v, 3).unwrap();
        assert_eq!(inv.lowest_exponent(), -1);
        assert_eq!(c(&inv, -1), BigRational::one());
        assert_eq!(c(&inv, 0), BigRational::zero());
        assert_eq!(inv.remainder_order(), 4);
        assert_eq!(inv.domain(), LaurentDomain::BothSidesPuncturedNeighborhood);
        assert!(
            inv.source_domain_conditions()
                .contains(&DomainCondition::NonZero(x.clone()))
        );

        let sinx = Expr::apply("sin", [x.clone()]);
        let s = laurent_series(&Expr::mul([sinx.clone(), pow(x.clone(), -2)]), &v, 4).unwrap();
        assert_eq!(c(&s, -1), BigRational::one());
        assert_eq!(c(&s, 1), q(-1, 6));
        assert_eq!(c(&s, 3), q(1, 120));
        let rem = Expr::mul([sinx, pow(x.clone(), -1)]);
        let s = laurent_series(&rem, &v, 4).unwrap();
        assert_eq!(c(&s, 0), BigRational::one());
        assert_eq!(c(&s, 2), q(-1, 6));
        assert_eq!(c(&s, 4), q(1, 120));
        assert_eq!(s.to_expr().domain_conditions(), rem.domain_conditions());
    }

    #[test]
    fn high_order_poles_and_domain_guards_request_more_precision() {
        let x = Expr::symbol("x");
        let variable = Symbol::new("x");
        let exp = Expr::apply("exp", [x.clone()]);
        let pole = Expr::mul([exp.clone(), pow(x.clone(), -48)]);
        let expanded = laurent_series(&pole, &variable, 3).unwrap();
        assert_eq!(expanded.lowest_exponent(), -48);
        assert_eq!(expanded.remainder_order(), 4);
        assert_eq!(c(&expanded, -48), BigRational::one());
        let factorial_coefficient =
            |n: u32| BigRational::new(BigInt::one(), (1..=n).map(BigInt::from).product());
        assert_eq!(c(&expanded, 0), factorial_coefficient(48));
        assert_eq!(c(&expanded, 3), factorial_coefficient(51));
        let deep = Expr::mul([exp.clone(), pow(x.clone(), -300)]);
        let expanded = laurent_series(&deep, &variable, 257).unwrap();
        assert_eq!(c(&expanded, 257), factorial_coefficient(557));

        let leading_unknown_at_initial_order =
            Expr::add(std::iter::once(exp).chain((0..=12).map(|degree| {
                Expr::mul([
                    Expr::from_normalized_rational(-factorial_coefficient(degree)),
                    pow(x.clone(), i64::from(degree)),
                ])
            })));
        let condition = DomainCondition::NonZero(leading_unknown_at_initial_order);
        let guarded = Expr::integer(9).with_domain_condition(condition);
        let certified = laurent_series(&guarded, &variable, 0).unwrap();
        assert_eq!(c(&certified, 0), q(9, 1));
        assert_eq!(certified.domain_conditions(), guarded.domain_conditions());
    }

    #[test]
    fn products_quotients_and_canceled_zeros_use_exact_coefficients() {
        let x = Expr::symbol("x");
        let v = Symbol::new("x");
        let one_plus = Expr::add([Expr::integer(1), x.clone()]);
        let p = Expr::mul([one_plus.clone(), pow(one_plus, -1)]);
        let s = laurent_series(&p, &v, 8).unwrap();
        assert_eq!(
            s.coefficients(),
            &std::collections::BTreeMap::from([(0, BigRational::one())])
        );
        let quotient = Expr::mul([
            Expr::apply("log", [Expr::add([Expr::integer(1), x.clone()])]),
            pow(x.clone(), -1),
        ]);
        let s = laurent_series(&quotient, &v, 5).unwrap();
        assert_eq!(c(&s, 0), BigRational::one());
        assert_eq!(c(&s, 1), q(-1, 2));
        assert_eq!(c(&s, 2), q(1, 3));
        assert_eq!(c(&s, 3), q(-1, 4));
        assert_eq!(c(&s, 4), q(1, 5));
        assert_eq!(c(&s, 5), q(-1, 6));
        let diff = Expr::add([
            Expr::apply("sin", [x.clone()]),
            Expr::mul([Expr::integer(-1), x.clone()]),
        ]);
        let s = laurent_series(&Expr::mul([diff, pow(x, -3)]), &v, 4).unwrap();
        assert_eq!(c(&s, 0), q(-1, 6));
        assert_eq!(c(&s, 2), q(1, 120));
        assert_eq!(c(&s, 4), q(-1, 5040));
    }

    #[test]
    fn log_domain_and_remainder_are_certified() {
        let x = Expr::symbol("x");
        let v = Symbol::new("x");
        let arg = Expr::add([Expr::integer(1), x]);
        let s = laurent_series(&Expr::apply("log", [arg.clone()]), &v, 4).unwrap();
        assert_eq!(c(&s, 1), BigRational::one());
        assert_eq!(c(&s, 2), q(-1, 2));
        assert_eq!(s.remainder_order(), 5);
        assert_eq!(
            s.function_domain_conditions(),
            &[DomainCondition::predicate(
                REAL_POSITIVE_DOMAIN_PREDICATE,
                [arg]
            )]
        );
    }

    #[test]
    fn essential_logarithmic_and_opaque_domain_cases_are_rejected() {
        let x = Expr::symbol("x");
        let v = Symbol::new("x");
        assert!(matches!(
            laurent_series(&Expr::apply("exp", [pow(x.clone(), -1)]), &v, 2),
            Err(LaurentError::UnsupportedEssentialSingularity { .. })
        ));
        assert!(matches!(
            laurent_series(&Expr::apply("sin", [pow(x.clone(), -1)]), &v, 2),
            Err(LaurentError::UnsupportedEssentialSingularity { .. })
        ));
        assert!(matches!(
            laurent_series(&Expr::apply("log", [x.clone()]), &v, 2),
            Err(LaurentError::UnsupportedLogarithmicSingularity { .. })
        ));
        let positive_x = x.with_domain_condition(DomainCondition::predicate(
            REAL_POSITIVE_DOMAIN_PREDICATE,
            [Expr::symbol("x")],
        ));
        assert!(matches!(
            laurent_series(&positive_x, &v, 2),
            Err(LaurentError::UncertifiedDomainCondition { .. })
        ));
        let opaque = Expr::symbol("x").with_domain_condition(DomainCondition::predicate(
            "test::opaque",
            [Expr::symbol("x")],
        ));
        assert!(matches!(
            laurent_series(&opaque, &v, 2),
            Err(LaurentError::UnsupportedDomainPredicate { .. })
        ));
    }

    #[test]
    fn unsupported_symbols_functions_and_resource_limits_are_typed() {
        let x = Expr::symbol("x");
        let v = Symbol::new("x");
        assert!(matches!(
            laurent_series(&Expr::symbol("y"), &v, 2),
            Err(LaurentError::UnsupportedSymbol { .. })
        ));
        assert!(matches!(
            laurent_series(&Expr::apply("tan", [x.clone()]), &v, 2),
            Err(LaurentError::UnsupportedFunction { .. })
        ));
        assert!(matches!(
            laurent_series(&x, &v, MAX_LAURENT_SERIES_ORDER + 1),
            Err(LaurentError::OrderLimitExceeded { .. })
        ));
        let too_large = Expr::pow(
            Expr::add([Expr::integer(1), x]),
            BigInt::from(i32::MAX) + BigInt::one(),
        )
        .unwrap();
        assert!(matches!(
            laurent_series(&too_large, &v, 2),
            Err(LaurentError::PowerLimitExceeded { .. })
        ));
    }

    #[test]
    fn puiseux_expands_the_radical_difference_through_absolute_order() {
        let x = Expr::symbol("x");
        let variable = Symbol::new("x");
        let shifted = Expr::add([Expr::integer(1), x.clone()]);
        let root = Expr::pow_rational(shifted, q(1, 2)).unwrap();
        let base = Expr::add([root, Expr::integer(-1)]);
        let sources = [
            Expr::pow_rational(base.clone(), q(3, 2)).unwrap(),
            real_power(base, Expr::from_normalized_rational(q(3, 2))),
        ];
        let expected = Expr::mul([
            Expr::pow_rational(Expr::from_normalized_rational(q(1, 2)), q(3, 2)).unwrap(),
            Expr::pow_rational(x.clone(), q(3, 2)).unwrap(),
            Expr::add([
                Expr::integer(1),
                Expr::mul([Expr::from_normalized_rational(q(-3, 8)), x.clone()]),
                Expr::mul([
                    Expr::from_normalized_rational(q(27, 128)),
                    pow(x.clone(), 2),
                ]),
                Expr::mul([Expr::from_normalized_rational(q(-143, 1024)), pow(x, 3)]),
            ]),
        ]);
        for source in sources {
            let expanded = puiseux_power_series(&source, &variable, 5).unwrap();
            assert_eq!(expanded.without_conditions(), expected.without_conditions());
            assert!(
                source
                    .domain_conditions()
                    .iter()
                    .all(|c| expanded.domain_conditions().contains(c))
            );
            let empty = puiseux_power_series(&source, &variable, 1).unwrap();
            assert_eq!(empty.as_rational(), Some(&BigRational::zero()));
            assert_eq!(empty.domain_conditions(), source.domain_conditions());
        }
    }

    #[test]
    fn puiseux_preserves_both_sided_cusps_and_left_hand_branches() {
        let x = Expr::symbol("x");
        let variable = Symbol::new("x");
        let left = Expr::mul([Expr::integer(-1), x.clone()]);
        let left_unit = Expr::add([Expr::integer(1), x.clone()]);
        let left_branch =
            Expr::pow_rational(Expr::mul([left.clone(), left_unit]), q(1, 2)).unwrap();
        let left_expected = Expr::mul([
            Expr::pow_rational(left, q(1, 2)).unwrap(),
            Expr::add([
                Expr::integer(1),
                Expr::mul([Expr::from_normalized_rational(q(1, 2)), x.clone()]),
            ]),
        ]);
        let even_monomial = pow(x.clone(), 2);
        let cusp = Expr::pow_rational(even_monomial.clone(), q(1, 2)).unwrap();
        let negative_even = Expr::mul([Expr::integer(-1), even_monomial]);
        let no_real_branch = Expr::pow_rational(negative_even.clone(), q(1, 2)).unwrap();
        let no_positive_branch = real_power(
            negative_even.clone(),
            Expr::from_normalized_rational(q(1, 3)),
        );
        let odd_root = Expr::pow_rational(negative_even, q(1, 3)).unwrap();

        assert_eq!(puiseux_power_series(&cusp, &variable, 1).unwrap(), cusp);
        assert_eq!(
            puiseux_power_series(&left_branch, &variable, 2)
                .unwrap()
                .without_conditions(),
            left_expected.without_conditions(),
        );
        assert!(puiseux_power_series(&odd_root, &variable, 1).is_ok());
        assert_eq!(
            puiseux_power_series(&no_positive_branch, &variable, 1),
            Err(LaurentError::NoRealPowerBranch),
        );
        assert_eq!(
            puiseux_power_series(&no_real_branch, &variable, 0),
            Err(LaurentError::NoRealPowerBranch),
        );
    }

    #[test]
    fn puiseux_negative_powers_retain_the_fractional_pole_and_tail() {
        let x = Expr::symbol("x");
        let variable = Symbol::new("x");
        let base = Expr::mul([x.clone(), Expr::add([Expr::integer(1), x.clone()])]);
        let source = Expr::pow_rational(base, q(-1, 2)).unwrap();
        let expected = Expr::mul([
            Expr::pow_rational(x.clone(), q(-1, 2)).unwrap(),
            Expr::add([
                Expr::integer(1),
                Expr::mul([Expr::from_normalized_rational(q(-1, 2)), x.clone()]),
                Expr::mul([Expr::from_normalized_rational(q(3, 8)), pow(x, 2)]),
            ]),
        ]);

        let expanded = puiseux_power_series(&source, &variable, 2).unwrap();

        assert_eq!(expanded.without_conditions(), expected.without_conditions());
        assert!(
            source
                .domain_conditions()
                .iter()
                .all(|c| expanded.domain_conditions().contains(c))
        );
    }

    #[test]
    fn puiseux_finds_the_first_nonzero_term_after_initial_precision() {
        let x = Expr::symbol("x");
        let variable = Symbol::new("x");
        let factorial_coefficient =
            |n: u32| BigRational::new(BigInt::one(), (1..=n).map(BigInt::from).product());
        let base = Expr::add(
            std::iter::once(Expr::apply("exp", [x.clone()])).chain((0..=12).map(|degree| {
                Expr::mul([
                    Expr::from_normalized_rational(-factorial_coefficient(degree)),
                    if degree == 0 {
                        Expr::integer(1)
                    } else {
                        pow(x.clone(), i64::from(degree))
                    },
                ])
            })),
        );
        let source = Expr::pow_rational(base, q(1, 2)).unwrap();
        let expected = Expr::mul([
            Expr::pow_rational(
                Expr::from_normalized_rational(factorial_coefficient(13)),
                q(1, 2),
            )
            .unwrap(),
            Expr::pow_rational(x, q(13, 2)).unwrap(),
        ]);

        let expanded = puiseux_power_series(&source, &variable, 7).unwrap();

        assert_eq!(expanded.without_conditions(), expected.without_conditions());
    }

    #[test]
    fn puiseux_composes_roots_and_preserves_symbolic_outer_coefficients() {
        let x = Expr::symbol("x");
        let a = Expr::symbol("a");
        let b = Expr::symbol("b");
        let power = |n, d| Expr::pow_rational(x.clone(), q(n, d)).unwrap();
        let root = Expr::apply("sqrt", [x.clone()]);
        let geometric = &root * pow(Expr::integer(1) - &x, -1);
        let exponential = Expr::apply("exp", [root]);
        let shifted_root = Expr::pow_rational(Expr::integer(1) + &x, q(1, 2)).unwrap();
        let cases = [
            (
                Expr::integer(1) + power(3, 2),
                4,
                Expr::integer(1) + power(3, 2),
            ),
            (
                &a * power(3, 2) + &b * power(2, 1),
                4,
                a * power(3, 2) + b * power(2, 1),
            ),
            (geometric, 2, power(1, 2) + power(3, 2)),
            (
                exponential,
                2,
                Expr::integer(1)
                    + power(1, 2)
                    + Expr::rational(1, 2).unwrap() * power(1, 1)
                    + Expr::rational(1, 6).unwrap() * power(3, 2)
                    + Expr::rational(1, 24).unwrap() * power(2, 1),
            ),
            (
                shifted_root * power(3, 2),
                3,
                power(3, 2) + Expr::rational(1, 2).unwrap() * power(5, 2),
            ),
        ];
        for (source, order, expected) in cases {
            let result = puiseux_power_series(&source, x.as_symbol().unwrap(), order).unwrap();
            assert_eq!(result.without_conditions(), expected.without_conditions());
            assert!(
                source
                    .domain_conditions()
                    .iter()
                    .all(|guard| result.domain_conditions().contains(guard))
            );
        }
    }

    #[test]
    fn puiseux_uses_common_grid_without_losing_real_branches() {
        let x = Expr::symbol("x");
        let root = |base, n, d| Expr::pow_rational(base, q(n, d)).unwrap();
        let cusp = root(pow(x.clone(), 2), 1, 2);
        let cases = [
            (cusp.clone() + &x, cusp + &x),
            (
                root(root(x.clone(), 1, 2), 1, 3) + root(x.clone(), 1, 5),
                root(x.clone(), 1, 6) + root(x.clone(), 1, 5),
            ),
            (
                Expr::integer(1) + root(-&x, 1, 2),
                Expr::integer(1) + root(-&x, 1, 2),
            ),
        ];
        for (source, expected) in cases {
            assert_eq!(
                puiseux_power_series(&source, x.as_symbol().unwrap(), 1)
                    .unwrap()
                    .without_conditions(),
                expected.without_conditions()
            );
        }
        let grid = root(x.clone(), 1, 17) + root(x.clone(), 1, 19);
        assert_eq!(
            puiseux_power_series(&grid, x.as_symbol().unwrap(), 1)
                .unwrap()
                .without_conditions(),
            grid.without_conditions()
        );
        let overflow = root(x.clone(), 1, 65_537) + root(x.clone(), 1, 65_539);
        assert!(matches!(
            puiseux_power_series(&overflow, x.as_symbol().unwrap(), 1),
            Err(LaurentError::RamificationLimitExceeded { .. })
        ));
    }

    #[test]
    fn puiseux_dispatch_expands_removable_holes() {
        let variable = Symbol::new("x");
        let x = Expr::symbol("x");
        let source = x.clone() * pow(Expr::apply("exp", [x.clone()]) - Expr::integer(1), -1);
        let expansion = puiseux_power_series(&source, &variable, 2).unwrap();
        let expected = Expr::integer(1) - &Expr::from_normalized_rational(q(1, 2)) * &x
            + Expr::from_normalized_rational(q(1, 12)) * pow(x, 2);
        assert_eq!(
            expansion.without_conditions(),
            expected.without_conditions()
        );
    }

    #[test]
    fn puiseux_keeps_the_real_inverse_trig_endpoint_branch() {
        let variable = Symbol::new("x");
        let x = Expr::symbol("x");
        let a = Expr::integer(1) - &x;
        let f = crate::math::real_arcsin(a);
        let expansion = puiseux_power_series(&f, &variable, 2).unwrap();
        let half = q(1, 2);
        let pi_half = Expr::from_normalized_rational(half.clone())
            * Expr::exact_constant(crate::ExactConstant::Pi);
        let root_two = Expr::pow_rational(Expr::integer(2), half.clone()).unwrap();
        let root_x = Expr::pow_rational(x.clone(), half).unwrap();
        let root = root_two * root_x;
        let expected =
            pi_half - &root * (Expr::integer(1) + &Expr::from_normalized_rational(q(1, 12)) * &x);
        assert_eq!(
            expansion.without_conditions(),
            expected.without_conditions()
        );
        assert!(
            f.domain_conditions()
                .iter()
                .all(|condition| expansion.domain_conditions().contains(condition))
        );
    }

    #[test]
    fn logarithmic_asymptotic_series_separates_growth_from_the_regular_germ() {
        let x = Expr::symbol("x");
        let variable = Symbol::new("x");
        let source = Expr::apply("log", [Expr::integer(1) + &x]);
        let actual = series_at_positive_infinity(&source, &variable, 2).unwrap();
        let expected = Expr::apply("log", [x.clone()]) + pow(x.clone(), -1)
            - Expr::from_normalized_rational(q(1, 2)) * pow(x, -2);
        assert_eq!(actual.without_conditions(), expected.without_conditions());
    }
}
