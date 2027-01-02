//! Exact distributional calculus on the real line.

mod piecewise;
mod regularity;
mod transforms;

use std::slice;

use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};
use thiserror::Error;

use crate::math::analysis::calculus::{DifferentiationError, differentiate};
use crate::math::analysis::integral_transforms::{dirac_delta, heaviside};
use crate::math::{
    ElementarySimplifyError, PiecewiseError, PolynomialUtilityOutcome, RealAlgebraicError,
    coefficient_in_variable, polynomial_q_in_degree_at_most,
};
use crate::{Expr, ExprError, ExprView, Symbol};

pub use piecewise::{PiecewiseDerivative, piecewise_distributional_derivative};
pub use transforms::{
    BoundarySide, KramersKronigInput, hilbert_transform, kramers_kronig,
    principal_value_reciprocal, sokhotski_plemelj,
};

use regularity::{Region, check_work, evaluate_trace, validate_domain, validate_smooth_value};

/// Largest derivative order with a representable signed affine scaling power.
pub const MAX_DISTRIBUTION_ORDER: usize = i32::MAX as usize;

/// Rejection of an input outside the exact distributional calculus.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum DistributionError {
    /// Computation interrupted by the caller or a deadline.
    #[error(transparent)]
    Cancelled(#[from] crate::Cancelled),
    /// A derivative order exceeds the documented bound.
    #[error("distribution derivative order {order} exceeds {MAX_DISTRIBUTION_ORDER}")]
    OrderLimit {
        /// Requested or generated order.
        order: usize,
    },
    /// The order encoded by a Dirac delta head is not a nonnegative integer.
    #[error("DiracDelta derivative order must be a nonnegative integer")]
    InvalidDeltaOrder,
    /// An argument requiring a unique simple real zero is not rational affine.
    #[error("expected an unrestricted rational affine argument with nonzero slope")]
    InvalidAffineArgument,
    /// The needed ordinary smoothness or domain could not be established.
    #[error("cannot certify smoothness and definedness on the required real region")]
    NotSmooth,
    /// The predicate does not belong to the supported comparison grammar.
    #[error("unsupported piecewise condition in branch {branch}")]
    UnsupportedPiecewiseCondition {
        /// Zero-based index in the ordered input.
        branch: usize,
    },
    /// No branch covers an open interval of the real line.
    #[error("the ordered piecewise function leaves an open interval uncovered")]
    UncoveredPiecewiseInterval,
    /// A singular term is not a supported distributional derivative input.
    #[error("unsupported distributional expression or product")]
    UnsupportedDistribution,
    /// The requested Hilbert transform is outside the supported exact table.
    #[error("input is outside the exact Hilbert transform table")]
    UnsupportedHilbertInput,
    /// A fixed expression-size bound was exceeded.
    #[error("distributional expression exceeds the {limit}-node limit")]
    ExpressionLimit {
        /// Largest accepted DAG size.
        limit: usize,
    },
    /// The resolved partition exceeds the exact Piecewise branch budget.
    #[error(transparent)]
    Piecewise(#[from] PiecewiseError),
    /// Ordinary differentiation of a regular term failed.
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
    /// A checked expression operation failed.
    #[error(transparent)]
    Expression(#[from] ExprError),
    /// Exact normalization of a boundary value failed.
    #[error(transparent)]
    Simplification(#[from] ElementarySimplifyError),
    /// Exact root certification for a regularity condition failed.
    #[error(transparent)]
    RealAlgebraic(#[from] RealAlgebraicError),
}

/// Differentiates a finite linear combination of smooth functions, affine
/// `Heaviside`, `abs`, and `DiracDelta(u[, n])` on the real line. Free
/// parameters are real. Singular terms may have factors independent of `x`.
/// `DiracDelta(u, n)` differentiates in its argument; the result uses unit
/// slope and incorporates the affine scaling into its coefficient.
/// The first derivative of `abs` uses `sign(u) = 2 Heaviside(u) - 1`.
/// Order zero returns the input unchanged.
///
/// # Errors
/// Rejects unsupported products, malformed distribution heads, uncertified
/// real-line domains, and orders above [`MAX_DISTRIBUTION_ORDER`].
pub fn distributional_derivative(
    expression: &Expr,
    variable: &Symbol,
    order: usize,
) -> Result<Expr, DistributionError> {
    check_order(order)?;
    check_work(expression)?;
    if order == 0 {
        return Ok(expression.clone());
    }
    validate_domain(expression, variable, Region::WHOLE_LINE)?;
    let derivative = addends(expression)
        .iter()
        .map(|term| derivative_term(term, variable, order))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Expr::add(derivative).with_conditions(expression.domain_conditions().iter().cloned()))
}

/// Expresses `δ⁽ⁿ⁾(a x + b)` in the unit-slope basis at `-b/a`, with the
/// coefficient `1/(|a| aⁿ)`. Differentiation is with respect to the argument.
///
/// # Errors
/// Rejects guarded or non-rational-affine arguments, zero slope, or an order
/// above [`MAX_DISTRIBUTION_ORDER`].
pub fn dirac_delta_derivative(
    argument: &Expr,
    variable: &Symbol,
    order: usize,
) -> Result<Expr, DistributionError> {
    check_order(order)?;
    let affine = Affine::parse(argument, variable)?;
    Ok(rational(affine.delta_weight(order)) * delta(affine.shift(variable), order))
}

/// Evaluates the action of `δ⁽ⁿ⁾(a x + b)` on a test expression smooth near
/// `c = -b/a`: `(-1)ⁿ f⁽ⁿ⁾(c) / (|a| aⁿ)`.
///
/// # Errors
/// Rejects invalid affine arguments, excessive orders, and expressions not
/// certified smooth at the support. No global decay condition is needed for
/// a distribution supported at a single point.
pub fn sift_dirac_delta_derivative(
    multiplier: &Expr,
    argument: &Expr,
    variable: &Symbol,
    order: usize,
) -> Result<Expr, DistributionError> {
    check_order(order)?;
    let affine = Affine::parse(argument, variable)?;
    check_work(multiplier)?;
    validate_smooth_value(multiplier)?;
    validate_domain(multiplier, variable, Region::At(&affine.center))?;
    let jet = regular_derivative(multiplier, variable, order)?;
    let trace = evaluate_trace(&jet, variable, &affine.center)?;
    let weight = affine.delta_weight(order);
    Ok(rational(if order.is_multiple_of(2) {
        weight
    } else {
        -weight
    }) * trace)
}

fn derivative_term(
    term: &Expr,
    variable: &Symbol,
    order: usize,
) -> Result<Expr, DistributionError> {
    crate::check_cancelled()?;
    let factors = match term.view() {
        ExprView::Mul(factors) => factors,
        _ => slice::from_ref(term),
    };
    let mut special = factors.iter().filter_map(|factor| match factor.view() {
        ExprView::Function { function, args }
            if matches!(function.name(), "Heaviside" | "abs" | "Abs" | "DiracDelta") =>
        {
            Some((factor, function.name(), args))
        }
        _ => None,
    });
    let Some((head, name, args)) = special.next() else {
        validate_smooth_value(term)?;
        return regular_derivative(term, variable, order);
    };
    if special.next().is_some() {
        return Err(DistributionError::UnsupportedDistribution);
    }
    let coefficient = Expr::mul(factors.iter().filter(|factor| *factor != head).cloned());
    if coefficient.contains_symbol(variable) {
        return Err(DistributionError::UnsupportedDistribution);
    }
    validate_smooth_value(&coefficient)?;
    let value = match (name, args) {
        ("Heaviside", [arg]) => {
            let affine = Affine::parse(arg, variable)?;
            rational(affine.slope.signum()) * delta(affine.shift(variable), order - 1)
        }
        ("abs" | "Abs", [arg]) => {
            let affine = Affine::parse(arg, variable)?;
            let magnitude = rational(affine.slope.abs());
            if order == 1 {
                2 * &magnitude * heaviside(affine.shift(variable)) - magnitude
            } else {
                2 * magnitude * delta(affine.shift(variable), order - 2)
            }
        }
        ("DiracDelta", [arg] | [arg, _]) => {
            let affine = Affine::parse(arg, variable)?;
            let prior_order = match args.get(1) {
                Some(value) => {
                    let n = value
                        .as_rational()
                        .filter(|n| n.is_integer() && !n.is_negative())
                        .ok_or(DistributionError::InvalidDeltaOrder)?;
                    let n = n
                        .to_usize()
                        .ok_or(DistributionError::OrderLimit { order: usize::MAX })?;
                    check_order(n)?;
                    n
                }
                None => 0,
            };
            let combined = prior_order
                .checked_add(order)
                .ok_or(DistributionError::OrderLimit { order: usize::MAX })?;
            check_order(combined)?;
            rational(affine.delta_weight(prior_order)) * delta(affine.shift(variable), combined)
        }
        _ => return Err(DistributionError::UnsupportedDistribution),
    };
    Ok(Expr::add(
        addends(&value).iter().map(|term| &coefficient * term),
    ))
}

fn regular_derivative(
    expression: &Expr,
    variable: &Symbol,
    order: usize,
) -> Result<Expr, DistributionError> {
    let mut result = expression.clone();
    for _ in 0..order {
        crate::check_cancelled()?;
        if result.is_zero() {
            break;
        }
        result = differentiate(&result, variable)?;
        check_work(&result)?;
    }
    Ok(result)
}

fn check_order(order: usize) -> Result<(), DistributionError> {
    crate::check_cancelled()?;
    if order > MAX_DISTRIBUTION_ORDER {
        return Err(DistributionError::OrderLimit { order });
    }
    Ok(())
}

fn delta(argument: Expr, order: usize) -> Expr {
    if order == 0 {
        dirac_delta(argument)
    } else {
        Expr::apply("DiracDelta", [argument, Expr::integer(order)])
    }
}

struct Affine {
    slope: BigRational,
    center: BigRational,
}

impl Affine {
    fn parse(argument: &Expr, variable: &Symbol) -> Result<Self, DistributionError> {
        check_work(argument)?;
        let [intercept, slope] = rational_coefficients(argument, variable)
            .filter(|[_, slope]: &[BigRational; 2]| !slope.is_zero())
            .ok_or(DistributionError::InvalidAffineArgument)?;
        let center = -intercept / &slope;
        Ok(Self { slope, center })
    }

    fn shift(&self, variable: &Symbol) -> Expr {
        shift(variable, &self.center)
    }

    fn delta_weight(&self, order: usize) -> BigRational {
        self.slope.pow(-(order as i32)) / self.slope.abs()
    }
}

fn shift(variable: &Symbol, center: &BigRational) -> Expr {
    Expr::from(variable) - rational(center.clone())
}

fn rational(value: BigRational) -> Expr {
    Expr::from_normalized_rational(value)
}

fn rational_coefficients<const N: usize>(
    expression: &Expr,
    variable: &Symbol,
) -> Option<[BigRational; N]> {
    if !expression.domain_conditions().is_empty() {
        return None;
    }
    let coefficients: [Expr; N] = coefficients(expression, variable)?;
    let mut values = std::array::from_fn(|_| BigRational::zero());
    for (value, coefficient) in values.iter_mut().zip(coefficients) {
        *value = coefficient.as_rational()?.clone();
    }
    Some(values)
}

fn coefficients<const N: usize>(expression: &Expr, variable: &Symbol) -> Option<[Expr; N]> {
    if polynomial_q_in_degree_at_most(expression, variable, (N - 1) as u32)
        != PolynomialUtilityOutcome::Value(true)
    {
        return None;
    }
    let mut values = std::array::from_fn(|_| Expr::integer(0));
    for (n, value) in values.iter_mut().enumerate() {
        let PolynomialUtilityOutcome::Value(coefficient) =
            coefficient_in_variable(expression, variable, n as u32)
        else {
            return None;
        };
        *value = coefficient;
    }
    Some(values)
}

fn addends(expression: &Expr) -> &[Expr] {
    match expression.view() {
        ExprView::Add(terms) => terms,
        _ => slice::from_ref(expression),
    }
}

#[cfg(test)]
mod tests {
    use crate::math::{HighPrecisionReal, PiecewiseEvaluation};
    use crate::{Assumptions, DomainCondition, Expr, Piecewise, Predicate, Symbol, parse_expr};

    use super::*;

    fn e(source: &str) -> Expr {
        parse_expr(source).unwrap_or_else(|error| panic!("invalid fixture {source:?}: {error}"))
    }

    #[test]
    fn elementary_jump_and_delta_derivatives() {
        let x = Symbol::new("x");
        for (input, order, expected) in [
            ("Heaviside(x)", 1, "DiracDelta(x)"),
            ("Heaviside(2-2*x)", 2, "-DiracDelta(x-1, 1)"),
            ("abs(x)", 1, "2*Heaviside(x)-1"),
            ("abs(x)", 2, "2*DiracDelta(x)"),
            ("Abs(2-2*x)", 3, "4*DiracDelta(x-1, 1)"),
            ("3*x^2 + 5*Heaviside(x)", 2, "6 + 5*DiracDelta(x, 1)"),
            ("DiracDelta(2-2*x, 1)", 2, "-1/4*DiracDelta(x-1, 3)"),
        ] {
            assert_eq!(
                distributional_derivative(&e(input), &x, order).unwrap(),
                e(expected),
                "{input}"
            );
        }
        let sign = distributional_derivative(&e("abs(x)"), &x, 1).unwrap();
        assert_eq!(
            distributional_derivative(&sign, &x, 1).unwrap(),
            e("2*DiracDelta(x)")
        );
        let scaled_sign = distributional_derivative(&e("3*abs(2-2*x)"), &x, 1).unwrap();
        assert_eq!(
            distributional_derivative(&scaled_sign, &x, 1).unwrap(),
            e("12*DiracDelta(x-1)")
        );
        assert_eq!(
            dirac_delta_derivative(&e("2-2*x"), &x, 0).unwrap(),
            e("1/2*DiracDelta(x-1)")
        );
        assert_eq!(
            dirac_delta_derivative(&e("2-2*x"), &x, 3).unwrap(),
            e("-1/16*DiracDelta(x-1, 3)")
        );
    }

    #[test]
    fn sifting_uses_the_derivative_sign_and_affine_jacobian() {
        let x = Symbol::new("x");
        for (test, argument, order, expected) in [
            ("x^3", "x-2", 1, "-12"),
            ("x^3", "x-2", 2, "12"),
            ("x^3", "2*x-4", 1, "-3"),
            ("x^3", "4-2*x", 1, "3"),
            ("x^3", "4-2*x", 2, "3/2"),
            ("x^-1", "x-2", 1, "1/4"),
            ("cos(x)", "x", 2, "-1"),
        ] {
            assert_eq!(
                sift_dirac_delta_derivative(&e(test), &e(argument), &x, order).unwrap(),
                e(expected)
            );
        }
    }

    #[test]
    fn ordered_piecewise_uses_right_minus_left_jets_and_ignores_point_values() {
        let x = Symbol::new("x");
        let source = Piecewise::new(
            [
                (e("Heaviside(x)"), Predicate::equal(e("x"), e("0"))),
                (e("x^2"), Predicate::negative(e("x"))),
                (e("2*x+3"), Predicate::negative(e("x-1"))),
                (e("log(x)"), Predicate::negative(e("x"))),
            ],
            Some(e("4*x")),
        )
        .unwrap();
        let first = piecewise_distributional_derivative(&source, &x, 1).unwrap();
        assert_eq!(first.singular(), &e("3*DiracDelta(x)-DiracDelta(x-1)"));
        assert_eq!(first.regular().branches()[0].value, e("2*x"));
        assert_eq!(first.regular().branches()[1].value, e("2"));
        assert_eq!(first.regular().default(), Some(&e("4")));
        let second = piecewise_distributional_derivative(&source, &x, 2).unwrap();
        assert_eq!(
            second.singular(),
            &e("3*DiracDelta(x,1)-DiracDelta(x-1,1)+2*DiracDelta(x)+2*DiracDelta(x-1)")
        );
        let third = piecewise_distributional_derivative(&source, &x, 3).unwrap();
        assert_eq!(
            third.singular(),
            &e(
                "3*DiracDelta(x,2)-DiracDelta(x-1,2)+2*DiracDelta(x,1)+2*DiracDelta(x-1,1)-2*DiracDelta(x)"
            )
        );
    }

    #[test]
    fn continuous_piecewise_cusp_has_only_a_second_derivative_delta() {
        let x = Symbol::new("x");
        let source = Piecewise::new(
            [
                (e("x"), Predicate::nonnegative(e("3*x"))),
                (e("-x"), Predicate::positive(e("-x"))),
            ],
            None,
        )
        .unwrap();
        let first = piecewise_distributional_derivative(&source, &x, 1).unwrap();
        assert!(first.singular().is_zero());
        let mut at_zero = Assumptions::new();
        at_zero
            .assume(Predicate::equal(e("x"), e("0")), true)
            .unwrap();
        assert!(
            matches!(first.regular().evaluate(&at_zero), PiecewiseEvaluation::Selected { value, .. } if value == e("1"))
        );
        let second = piecewise_distributional_derivative(&source, &x, 2).unwrap();
        assert_eq!(second.singular(), &e("2*DiracDelta(x)"));
    }

    #[test]
    fn factored_interval_predicate_produces_an_ordered_box_jump() {
        let x = Symbol::new("x");
        let source = Piecewise::new(
            [(e("1"), Predicate::positive(e("x*(1-x)*(x-2)^2")))],
            Some(e("0")),
        )
        .unwrap();
        let first = piecewise_distributional_derivative(&source, &x, 1).unwrap();
        assert_eq!(first.singular(), &e("DiracDelta(x)-DiracDelta(x-1)"));
    }

    #[test]
    fn piecewise_rational_smoothness_is_certified_on_the_active_cells() {
        let x = Symbol::new("x");
        let source = Piecewise::new(
            [(e("(x-1)^-1"), Predicate::negative(e("x")))],
            Some(e("sin(x)")),
        )
        .unwrap();
        let first = piecewise_distributional_derivative(&source, &x, 1).unwrap();
        assert_eq!(first.singular(), &e("DiracDelta(x)"));
        assert_eq!(first.regular().default(), Some(&e("cos(x)")));
        let source =
            Piecewise::new([(e("(x+1)^-1"), Predicate::negative(e("x")))], Some(e("0"))).unwrap();
        assert_eq!(
            piecewise_distributional_derivative(&source, &x, 1),
            Err(DistributionError::NotSmooth)
        );
    }

    #[test]
    fn principal_value_and_boundary_values_distinguish_signed_and_unsigned_scaling() {
        let x = Symbol::new("x");
        assert_eq!(
            principal_value_reciprocal(&e("x"), &x).unwrap(),
            e("PrincipalValueReciprocal(x)")
        );
        let argument = e("2-2*x");
        assert_eq!(
            principal_value_reciprocal(&argument, &x).unwrap(),
            e("-1/2*PrincipalValueReciprocal(x-1)")
        );
        assert_eq!(
            sokhotski_plemelj(&argument, &x, BoundarySide::Upper).unwrap(),
            e("-1/2*PrincipalValueReciprocal(x-1)-1/2*I()*Pi()*DiracDelta(x-1)")
        );
        assert_eq!(
            sokhotski_plemelj(&argument, &x, BoundarySide::Lower).unwrap(),
            e("-1/2*PrincipalValueReciprocal(x-1)+1/2*I()*Pi()*DiracDelta(x-1)")
        );
    }

    #[test]
    fn hilbert_transform_exact_pairs_and_linearity() {
        let x = Symbol::new("x");
        for (input, expected) in [
            ("3 + 2*sin(2*x+b) - cos(-3*x)", "-2*cos(2*x+b)+sin(-3*x)"),
            ("cos(Pi()*x)", "sin(Pi()*x)"),
            ("DiracDelta(x-2)", "PrincipalValueReciprocal(x-2)*Pi()^-1"),
            ("exp(-x^2)", "exp(-x^2)*Erfi(x)"),
            ("PrincipalValueReciprocal(x-2)", "-Pi()*DiracDelta(x-2)"),
            ("(x^2+1)^-1", "x*(x^2+1)^-1"),
            ("x*(x^2+1)^-1", "-(x^2+1)^-1"),
            ("(x-3)*(4*x^2-24*x+52)^-1", "-2*(4*x^2-24*x+52)^-1"),
            ("((x-3)^2+4)^-1", "1/2*(x-3)*((x-3)^2+4)^-1"),
        ] {
            assert_eq!(
                hilbert_transform(&e(input), &x).unwrap(),
                e(expected),
                "{input}"
            );
        }
        let half = BigRational::new(1.into(), 2.into());
        let sqrt_two = Expr::pow_rational(Expr::integer(2), half.clone()).unwrap();
        let inverse_sqrt_two = Expr::pow_rational(Expr::integer(2), -half).unwrap();
        let lorentzian = e("(x^2+2)^-1");
        let conjugate = e("x*(x^2+2)^-1");
        assert_eq!(
            hilbert_transform(&lorentzian, &x).unwrap(),
            inverse_sqrt_two * &conjugate
        );
        assert_eq!(
            hilbert_transform(&conjugate, &x).unwrap(),
            -sqrt_two * lorentzian
        );
    }

    #[test]
    fn hilbert_gaussian_pair_satisfies_the_ode_and_decay_scaling() {
        let x = Symbol::new("x");
        let transformed = hilbert_transform(&e("exp(-x^2)"), &x).unwrap();
        let derivative = crate::differentiate(&transformed, &x).unwrap();
        let residual = derivative
            + Expr::mul([Expr::integer(2), Expr::symbol("x"), transformed.clone()])
            - Expr::mul([
                Expr::integer(2),
                Expr::pow_rational(crate::pi(), -BigRational::new(1.into(), 2.into())).unwrap(),
            ]);
        let point =
            HighPrecisionReal::from_f64(0.5, crate::math::numeric::eval::binary64_work_precision())
                .unwrap();
        let bindings = std::collections::BTreeMap::from([(x.clone(), point)]);
        let value = crate::math::numeric::eval::evaluate_real_binary64(
            &residual.without_conditions(),
            &bindings,
        )
        .unwrap();
        assert!(value.abs() < 1e-12, "Gaussian Hilbert ODE residual {value}");

        let half = BigRational::new(1.into(), 2.into());
        let root_two = Expr::pow_rational(Expr::integer(2), half).unwrap();
        let scaled = hilbert_transform(&e("exp(-2*x^2)"), &x).unwrap();
        assert_eq!(
            scaled,
            Expr::mul([
                Expr::apply("Erfi", [Expr::mul([root_two.clone(), e("x")])]),
                e("exp(-2*x^2)"),
            ]),
        );

        let scaled_residual = crate::differentiate(&scaled, &x).unwrap()
            + Expr::mul([Expr::integer(4), Expr::symbol("x"), scaled])
            - Expr::mul([
                Expr::integer(2),
                root_two,
                Expr::pow_rational(crate::pi(), -BigRational::new(1.into(), 2.into())).unwrap(),
            ]);
        let value = crate::math::numeric::eval::evaluate_real_binary64(
            &scaled_residual.without_conditions(),
            &bindings,
        )
        .unwrap();
        assert!(value.abs() < 1e-12, "scaled Gaussian ODE residual {value}");
    }

    #[test]
    fn kramers_kronig_recovers_both_parts_of_an_upper_half_plane_response() {
        let x = Symbol::new("x");
        let real = e("x*(x^2+1)^-1");
        let imaginary = e("-(x^2+1)^-1");
        assert_eq!(
            kramers_kronig(&real, &x, KramersKronigInput::Real).unwrap(),
            imaginary
        );
        assert_eq!(
            kramers_kronig(&imaginary, &x, KramersKronigInput::Imaginary).unwrap(),
            real
        );
    }

    #[test]
    fn unsupported_inputs_fail_closed() {
        let x = Symbol::new("x");
        for argument in [e("0"), e("x^2"), e("a*x"), e("I()*x")] {
            assert_eq!(
                dirac_delta_derivative(&argument, &x, 0),
                Err(DistributionError::InvalidAffineArgument)
            );
            assert_eq!(
                principal_value_reciprocal(&argument, &x),
                Err(DistributionError::InvalidAffineArgument)
            );
            assert_eq!(
                sokhotski_plemelj(&argument, &x, BoundarySide::Upper),
                Err(DistributionError::InvalidAffineArgument)
            );
        }
        for malformed in ["DiracDelta(x,-1)", "DiracDelta(x,1/2)", "DiracDelta(x,n)"] {
            assert_eq!(
                distributional_derivative(&e(malformed), &x, 1),
                Err(DistributionError::InvalidDeltaOrder)
            );
        }
        let order = MAX_DISTRIBUTION_ORDER + 1;
        assert_eq!(
            distributional_derivative(&e("x"), &x, order),
            Err(DistributionError::OrderLimit { order })
        );
        assert_eq!(
            distributional_derivative(&e("DiracDelta(x,16)"), &x, 1),
            Ok(e("DiracDelta(x,17)"))
        );
        assert_eq!(
            distributional_derivative(&e("x*Heaviside(x)"), &x, 1),
            Err(DistributionError::UnsupportedDistribution)
        );
        assert!(sift_dirac_delta_derivative(&e("x^-1"), &e("x"), &x, 1).is_err());
        assert!(sift_dirac_delta_derivative(&e("abs(x)"), &e("x"), &x, 1).is_err());
        assert!(hilbert_transform(&e("x^-1"), &x).is_err());
        assert!(hilbert_transform(&e("x^-1").without_conditions(), &x).is_err());
        assert!(hilbert_transform(&e("(x^2-1)^-1"), &x).is_err());
        assert!(hilbert_transform(&e("sin(a*x)"), &x).is_err());
        assert!(hilbert_transform(&e("cos(I()*x)"), &x).is_err());
        let guarded =
            e("sin(x)").with_domain_condition(DomainCondition::predicate("opaque", [e("x")]));
        assert_eq!(
            hilbert_transform(&guarded, &x),
            Err(DistributionError::NotSmooth)
        );
        assert_eq!(
            distributional_derivative(&guarded, &x, 1),
            Err(DistributionError::NotSmooth)
        );
        assert!(kramers_kronig(&e("I()*x*(x^2+1)^-1"), &x, KramersKronigInput::Real).is_err());
    }

    #[test]
    fn unsupported_or_incomplete_piecewise_partitions_fail_closed() {
        let x = Symbol::new("x");
        let incomplete = Piecewise::new([(e("x"), Predicate::positive(e("x")))], None).unwrap();
        assert_eq!(
            piecewise_distributional_derivative(&incomplete, &x, 1),
            Err(DistributionError::UncoveredPiecewiseInterval)
        );
        let nonlinear =
            Piecewise::new([(e("x"), Predicate::negative(e("x^2-1")))], Some(e("0"))).unwrap();
        assert_eq!(
            piecewise_distributional_derivative(&nonlinear, &x, 1),
            Err(DistributionError::UnsupportedPiecewiseCondition { branch: 0 })
        );
        let singular_trace =
            Piecewise::new([(e("x^-1"), Predicate::negative(e("x")))], Some(e("0"))).unwrap();
        assert_eq!(
            piecewise_distributional_derivative(&singular_trace, &x, 1),
            Err(DistributionError::NotSmooth)
        );
    }
}
