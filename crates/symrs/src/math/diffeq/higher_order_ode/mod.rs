//! Exact scalar linear ODEs: constant-coefficient solutions and local second-order series.

use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};
use symrs_algebra::extension::ExtensionError;
use symrs_algebra::{PolynomialConversionError, UniPolynomial};
use thiserror::Error;

use crate::{Expr, ExprView, Symbol};

mod forcing;
mod roots;
mod series;

pub(super) use forcing::{parse_polynomial, polynomial_particular};
pub(super) use roots::square_root;
pub(crate) use roots::{CharacteristicRoot, characteristic_roots};

const MAX_INPUT_DEGREE: usize = 256;
const MAX_RATIONAL_BITS: u64 = 4_096;
const MAX_EXPRESSION_DEPTH: usize = 64;
pub(super) const MAX_EXPRESSION_VISITS: usize = 16_384;

/// An exact solution of a scalar, real constant-coefficient linear ODE.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NthOrderOdeSolution {
    expression: Expr,
    particular: Expr,
    basis: Vec<Expr>,
    constants: Vec<Symbol>,
}

impl NthOrderOdeSolution {
    /// The particular solution plus the arbitrary linear combination of the basis.
    pub fn expression(&self) -> &Expr {
        &self.expression
    }

    /// One exact solution of the forced equation (zero for zero forcing).
    pub fn particular_solution(&self) -> &Expr {
        &self.particular
    }

    /// A real fundamental basis of the homogeneous equation.
    pub fn homogeneous_basis(&self) -> &[Expr] {
        &self.basis
    }

    /// Fresh arbitrary constants, in the same order as the basis.
    pub fn integration_constants(&self) -> &[Symbol] {
        &self.constants
    }
}

/// Two normalized formal solutions at a point of a second-order linear ODE.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OdePowerSeriesSolution {
    basis: [Expr; 2],
    exponents: [Expr; 2],
}

impl OdePowerSeriesSolution {
    /// The two truncated basis expressions, without an order/remainder node.
    pub fn basis(&self) -> &[Expr] {
        &self.basis
    }

    /// Indicial roots in the order of the basis, or the upper/lower root for
    /// the real and imaginary modes of a nonreal pair, respectively.
    pub fn base_exponents(&self) -> &[Expr] {
        &self.exponents
    }
}

/// Why the solver could not construct an exact solution.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum HigherOrderOdeError {
    #[error("a positive-order equation needs a nonzero leading coefficient")]
    InvalidOrder,
    #[error("the dependent and independent variables must be distinct")]
    CollidingSymbols,
    #[error("the constant-coefficient operator requires exact rational coefficients")]
    NonRationalCoefficient,
    #[error("forcing is outside the supported exponential, trigonometric and polynomial modes")]
    UnsupportedForcing,
    #[error(
        "an exact rational center and three univariate rational-function or ordinary-point Taylor coefficients are required"
    )]
    InvalidSeriesInput,
    #[error("source domain restrictions are outside the supported coefficient or forcing class")]
    UnsupportedDomain,
    #[error("the expansion center is irregular singular")]
    IrregularSingularPoint,
    #[error("an exact ODE computation exceeded the {0} limit")]
    ResourceLimit(&'static str),
    #[error(transparent)]
    Factorization(#[from] symrs_algebra::FactorizationError),
    #[error(transparent)]
    AlgebraicRoot(#[from] ExtensionError),
}

/// Solves `sum_j coeffs[j] * y^(j) = forcing` in ascending derivative order.
///
/// Coefficients must be exact rationals with nonzero last entry. Forcing is a
/// sum of rational polynomials times exponentials and at most one sine or cosine
/// per term, with rational affine arguments. Resonance is handled exactly.
/// Squared sine/cosine terms are reduced to harmonics. For a second-order
/// operator, a rational multiple of a phase-matched secant or cosecant uses
/// variation of parameters with its original nonzero guard, and affine impulses
/// at nonnegative times use a distributional, causal response on `x >= 0`.
/// The degree and work limits of the exact polynomial factorizer apply.
pub fn solve_nth_order_constant_ode(
    coeffs: &[Expr],
    forcing: &Expr,
    func: &Symbol,
    var: &Symbol,
) -> Result<NthOrderOdeSolution, HigherOrderOdeError> {
    if func == var {
        return Err(HigherOrderOdeError::CollidingSymbols);
    }
    let order = coeffs
        .len()
        .checked_sub(1)
        .filter(|n| *n > 0)
        .ok_or(HigherOrderOdeError::InvalidOrder)?;
    if order > symrs_algebra::FactorizationLimits::default().max_degree {
        return Err(HigherOrderOdeError::ResourceLimit("characteristic degree"));
    }
    let coeffs = coeffs
        .iter()
        .map(|coefficient| exact_rational(coefficient, HigherOrderOdeError::NonRationalCoefficient))
        .collect::<Result<Vec<_>, _>>()?;
    if coeffs[order].is_zero() {
        return Err(HigherOrderOdeError::InvalidOrder);
    }
    let x = Expr::symbol(var.name());
    let particular = forcing::particular_solution(&coeffs, forcing, var, &x)?;
    let basis = roots::homogeneous_basis(&coeffs, var, &x)?;
    assert_eq!(
        basis.len(),
        order,
        "certified characteristic roots account for the full order"
    );
    let constants: Vec<_> = (1..)
        .map(|i| Symbol::new(format!("C{i}")))
        .filter(|constant| constant != var && constant != func)
        .take(order)
        .collect();
    let expression = Expr::add(
        std::iter::once(particular.clone()).chain(
            basis
                .iter()
                .zip(&constants)
                .map(|(mode, constant)| Expr::mul([Expr::symbol(constant.name()), mode.clone()])),
        ),
    );
    Ok(NthOrderOdeSolution {
        expression,
        particular,
        basis,
        constants,
    })
}

/// Computes a local basis for `p0*y + p1*y' + p2*y'' = 0` at `x0`.
///
/// Coefficients are univariate rational functions over Q, or expressions with
/// exact rational Taylor jets at an ordinary point. `x0` is rational.
/// `order` is the number of retained coefficients starting at each indicial
/// exponent, not an absolute power cutoff. At an ordinary point the exponents
/// are 0 and 1, so the two series have initial jets `(1, 0)` and `(0, 1)` when
/// `order >= 2`. Fractional, oscillatory and logarithmic modes use `x - x0 > 0`.
///
/// A double indicial root gives a single-log second solution. When distinct
/// roots differ by a positive integer the lower series gets a logarithm exactly
/// when its recurrence is obstructed; its free coefficient at that index is
/// set to zero. Irregular singular points and parameters are not supported.
pub fn solve_ode_power_series(
    ode_coeffs: &[Expr],
    var: &Symbol,
    x0: &Expr,
    order: usize,
) -> Result<OdePowerSeriesSolution, HigherOrderOdeError> {
    series::solve(ode_coeffs, var, x0, order)
}

fn exact_rational(
    expr: &Expr,
    invalid: HigherOrderOdeError,
) -> Result<BigRational, HigherOrderOdeError> {
    if !expr.domain_conditions().is_empty() {
        return Err(HigherOrderOdeError::UnsupportedDomain);
    }
    let value = expr.as_rational().ok_or_else(|| invalid.clone())?;
    validate_rational(value, &invalid)?;
    Ok(value.clone())
}

fn validate_rational(
    value: &BigRational,
    invalid: &HigherOrderOdeError,
) -> Result<(), HigherOrderOdeError> {
    if !value.denom().is_positive() {
        return Err(invalid.clone());
    }
    if value.numer().bits().max(value.denom().bits()) > MAX_RATIONAL_BITS {
        return Err(HigherOrderOdeError::ResourceLimit("input rational size"));
    }
    let normalized = BigRational::new(value.numer().clone(), value.denom().clone());
    if normalized.numer() != value.numer() || normalized.denom() != value.denom() {
        return Err(invalid.clone());
    }
    Ok(())
}

fn check_rational_input(
    allow_negative_powers: bool,
    expr: &Expr,
    var: &Symbol,
    remaining: &mut usize,
    invalid: &HigherOrderOdeError,
) -> Result<(), HigherOrderOdeError> {
    rational_degrees(expr, var, remaining, 0, allow_negative_powers, invalid).map(|_| ())
}

// Bound sparse expansion before handing untrusted expressions to the algebra kernel.
fn rational_degrees(
    expr: &Expr,
    var: &Symbol,
    remaining: &mut usize,
    depth: usize,
    allow_negative_powers: bool,
    invalid: &HigherOrderOdeError,
) -> Result<[usize; 2], HigherOrderOdeError> {
    if depth == MAX_EXPRESSION_DEPTH || *remaining == 0 {
        return Err(HigherOrderOdeError::ResourceLimit("expression complexity"));
    }
    *remaining -= 1;
    let mut visit = |child| {
        rational_degrees(
            child,
            var,
            remaining,
            depth + 1,
            allow_negative_powers,
            invalid,
        )
    };
    let degrees = match expr.view() {
        ExprView::Rational(value) => {
            validate_rational(value, invalid)?;
            [0, 0]
        }
        ExprView::Symbol(symbol) if symbol == var => [1, 0],
        ExprView::Add(terms) => {
            let [mut num, mut den] = [0, 0];
            for term in terms {
                let [a, b] = visit(term)?;
                num = (num + b).max(a + den);
                den += b;
                check_degree([num, den])?;
            }
            [num, den]
        }
        ExprView::Mul(factors) => {
            let [mut num, mut den] = [0, 0];
            for factor in factors {
                let [a, b] = visit(factor)?;
                num += a;
                den += b;
                check_degree([num, den])?;
            }
            [num, den]
        }
        ExprView::Pow { base, exponent } => {
            if exponent.is_negative() && !allow_negative_powers {
                return Err(invalid.clone());
            }
            let magnitude = exponent
                .abs()
                .to_usize()
                .filter(|n| *n <= MAX_INPUT_DEGREE)
                .ok_or(HigherOrderOdeError::ResourceLimit("input power"))?;
            let [a, b] = visit(base)?;
            if exponent.is_negative() {
                [b * magnitude, a * magnitude]
            } else {
                [a * magnitude, b * magnitude]
            }
        }
        _ => return Err(invalid.clone()),
    };
    check_degree(degrees)?;
    Ok(degrees)
}

fn check_degree(degrees: [usize; 2]) -> Result<(), HigherOrderOdeError> {
    if degrees.into_iter().any(|d| d > MAX_INPUT_DEGREE) {
        return Err(HigherOrderOdeError::ResourceLimit(
            "input polynomial degree",
        ));
    }
    Ok(())
}

fn dense_polynomial(
    polynomial: &symrs_algebra::Polynomial,
    var: &Symbol,
    invalid: HigherOrderOdeError,
) -> Result<UniPolynomial, HigherOrderOdeError> {
    UniPolynomial::from_polynomial(polynomial, var, MAX_INPUT_DEGREE).map_err(|error| match error {
        PolynomialConversionError::VariableMismatch(_) => invalid,
        PolynomialConversionError::DegreeLimit { .. } => {
            HigherOrderOdeError::ResourceLimit("input polynomial degree")
        }
    })
}

fn rational(value: BigRational) -> Expr {
    Expr::from_normalized_rational(value)
}

fn polynomial_term(coeff: Expr, x: &Expr, degree: usize) -> Expr {
    if degree == 0 {
        return coeff;
    }
    Expr::mul([
        coeff,
        Expr::pow(x.clone(), degree).expect("nonnegative integer degree"),
    ])
}

fn elementary(name: &str, argument: Expr, at_zero: i32) -> Expr {
    if argument.as_rational().is_some_and(Zero::is_zero) {
        Expr::integer(at_zero)
    } else {
        Expr::apply(name, [argument])
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::mutable_key_type)] // Expr keys are immutable apart from their derived hash cache.

    use std::collections::HashMap;

    use num_rational::BigRational;
    use symrs_algebra::{Polynomial, RationalFunction};

    use super::*;
    use crate::math::differentiate;
    use crate::traversal::substitute;

    #[test]
    fn repeated_roots_and_three_forcing_families_certify_exact_residuals() {
        let var = Symbol::new("x");
        let x = Expr::symbol("x");
        let exp = Expr::apply("exp", [x.clone()]);
        let angle = Expr::mul([Expr::integer(2), x.clone()]);
        let sine = Expr::apply("sin", [angle.clone()]);
        let cosine = Expr::apply("cos", [angle]);
        let forcing = Expr::add([
            Expr::mul([x.clone(), exp.clone()]),
            sine.clone(),
            power(&x, 2),
        ]);
        // The operator is (D-1)^2 * (D^2+4). Both nonpolynomial terms resonate.
        let operator = [4, -8, 5, -2, 1].map(Expr::integer);
        let solution =
            solve_nth_order_constant_ode(&operator, &forcing, &Symbol::new("C1"), &var).unwrap();
        assert_eq!(solution.homogeneous_basis().len(), 4);
        assert_eq!(solution.integration_constants()[0].name(), "C2");
        let freeze = HashMap::from([
            (exp, Expr::symbol("E0")),
            (sine, Expr::symbol("S0")),
            (cosine, Expr::symbol("K0")),
        ]);
        let actual = apply_operator(&operator, solution.particular_solution(), &var);
        let residual = Expr::add([actual, Expr::mul([Expr::integer(-1), forcing])]);
        assert_zero(&substitute(&residual, &freeze).unwrap());
        for basis in solution.homogeneous_basis() {
            assert_zero(&substitute(&apply_operator(&operator, basis, &var), &freeze).unwrap());
        }
    }
    #[test]
    fn squared_and_factored_harmonics_use_the_same_certified_forcing_modes() {
        let var = Symbol::new("x");
        let x = Expr::symbol("x");
        let cos2 = Expr::apply("cos", [Expr::mul([Expr::integer(2), x.clone()])]);
        let half = rational(BigRational::new(1.into(), 2.into()));
        let rewritten = Expr::mul([
            half.clone(),
            Expr::add([
                Expr::integer(1),
                Expr::mul([Expr::integer(-1), cos2.clone()]),
            ]),
        ]);
        let square = power(&Expr::apply("sin", [x]), 2);
        let expected = Expr::add([
            half,
            Expr::mul([rational(BigRational::new(1.into(), 6.into())), cos2]),
        ]);
        for forcing in [square, rewritten] {
            let solution = solve_nth_order_constant_ode(
                &[1, 0, 1].map(Expr::integer),
                &forcing,
                &Symbol::new("y"),
                &var,
            )
            .unwrap();
            assert_eq!(solution.particular_solution(), &expected);
        }
    }

    #[test]
    fn irreducible_cubic_roots_use_exact_indices_without_capturing_the_independent_variable() {
        let var = Symbol::new("t");
        let operator = [-2, 0, 0, 1].map(|i| BigRational::from_integer(i.into()));
        let roots = characteristic_roots(&operator, &var).unwrap();
        let [
            (CharacteristicRoot::Real(real), 1),
            (CharacteristicRoot::Pair { re, im }, 1),
        ] = roots.as_slice()
        else {
            panic!("expected one real root and one conjugate pair");
        };
        for coordinate in [real, re, im] {
            assert!(!coordinate.contains_symbol(&var));
        }
        assert!(
            matches!(real.view(), ExprView::Function { function, .. } if function.name() == "Root")
        );
        assert!(
            matches!(im.view(), ExprView::Function { function, .. } if function.name() == "Im")
        );
    }

    #[test]
    fn reciprocal_harmonic_response_preserves_the_pole_and_both_charts() {
        use crate::math::numeric::eval::evaluate_real;
        use symrs_algebra::high_precision::{BinaryPrecision, HighPrecisionReal};

        let var = Symbol::new("x");
        let x = Expr::symbol("x");
        let operator = [1, 0, 1].map(Expr::integer);
        let cosine = Expr::apply("cos", [x]);
        let forcing = Expr::pow(cosine, -1).unwrap();
        let solution =
            solve_nth_order_constant_ode(&operator, &forcing, &Symbol::new("y"), &var).unwrap();
        let particular = solution.particular_solution();
        assert_eq!(particular.domain_conditions(), forcing.domain_conditions());
        // The two sample points are away from the pole. Verify the expression
        // and guard independently of the numerical predicate decision engine.
        let residual = Expr::add([
            apply_operator(&operator, particular, &var),
            Expr::mul([Expr::integer(-1), forcing]),
        ]);
        let precision = BinaryPrecision::new(64).unwrap();
        for x in [0.2, 2.0] {
            let binding = std::collections::BTreeMap::from([(
                var.clone(),
                HighPrecisionReal::from_f64(x, precision).unwrap(),
            )]);
            assert!(
                evaluate_real(&residual.without_conditions(), &binding, precision)
                    .unwrap()
                    .to_f64()
                    .unwrap()
                    .abs()
                    < 1e-14
            );
        }
    }

    #[test]
    fn delayed_impulse_uses_the_causal_transfer_function() {
        let var = Symbol::new("x");
        let x = Expr::symbol("x");
        let shift = Expr::add([x.clone(), Expr::integer(-1)]);
        let operator = [1, 0, 1].map(Expr::integer);
        let impulse = Expr::apply("DiracDelta", [shift.clone()]);
        let solution =
            solve_nth_order_constant_ode(&operator, &impulse, &Symbol::new("y"), &var).unwrap();
        let particular = solution.particular_solution();
        let expected = Expr::mul([
            Expr::apply("Heaviside", [shift.clone()]),
            Expr::apply("sin", [shift]),
        ]);
        assert_eq!(particular.without_conditions(), expected);
        assert!(!particular.domain_conditions().is_empty());
        let negative_delay = Expr::apply("DiracDelta", [Expr::add([Expr::integer(1), x])]);
        assert_eq!(
            solve_nth_order_constant_ode(&operator, &negative_delay, &Symbol::new("y"), &var),
            Err(HigherOrderOdeError::UnsupportedForcing)
        );
    }

    #[test]
    fn biquadratic_complex_modes_use_explicit_radicals() {
        let var = Symbol::new("x");
        let x = Expr::symbol("x");
        let operator = [1, 0, 0, 0, 1].map(Expr::integer);
        let solution =
            solve_nth_order_constant_ode(&operator, &Expr::integer(0), &Symbol::new("y"), &var)
                .unwrap();
        let angle = Expr::mul([roots::square_root(BigRational::new(1.into(), 2.into())), x]);
        use crate::math::numeric::eval::evaluate_real;
        use symrs_algebra::high_precision::{BinaryPrecision, HighPrecisionReal};

        let precision = BinaryPrecision::new(64).unwrap();
        let at_one = std::collections::BTreeMap::from([(
            var.clone(),
            HighPrecisionReal::from_f64(1.0, precision).unwrap(),
        )]);
        let first = &solution.homogeneous_basis()[0];
        let derivative = differentiate(first, &var).unwrap();
        assert!(
            (evaluate_real(first, &at_one, precision)
                .unwrap()
                .to_f64()
                .unwrap()
                - 0.374_852_808_620_382_3)
                .abs()
                < 1e-14
        );
        assert!(
            evaluate_real(&derivative, &at_one, precision)
                .unwrap()
                .to_f64()
                .unwrap()
                .is_finite()
        );

        let mut expected = Vec::new();
        for exponent in [Expr::mul([Expr::integer(-1), angle.clone()]), angle.clone()] {
            for function in ["cos", "sin"] {
                expected.push(Expr::mul([
                    Expr::apply("exp", [exponent.clone()]),
                    Expr::apply(function, [angle.clone()]),
                ]));
            }
        }
        assert_eq!(solution.homogeneous_basis(), expected);
        for mode in solution.homogeneous_basis() {
            assert!(differentiate(mode, &var).is_ok());
        }
    }

    #[test]
    fn analytic_coefficient_jets_feed_the_ordinary_recurrence() {
        let var = Symbol::new("x");
        let x = Expr::symbol("x");
        let zero = Expr::integer(0);
        let negative_exp = Expr::mul([Expr::integer(-1), Expr::apply("exp", [x.clone()])]);
        let operator = [negative_exp, zero.clone(), Expr::integer(1)];
        let solution = solve_ode_power_series(&operator, &var, &zero, 6).unwrap();
        let expected = [
            vec![(0, 1), (2, 2), (3, 6), (4, 12), (5, 24)],
            vec![(1, 1), (3, 6), (4, 12), (5, 30), (6, 72)],
        ];
        let expected = expected.map(|basis| {
            Expr::add(basis.into_iter().map(|(degree, denominator)| {
                polynomial_term(
                    rational(BigRational::new(1.into(), denominator.into())),
                    &x,
                    degree,
                )
            }))
        });
        for (basis, expected) in solution.basis().iter().zip(expected) {
            assert_eq!(crate::transformer::expand(basis).unwrap(), expected);
        }
        let singular = [operator[0].clone(), zero.clone(), power(&x, 2)];
        assert_eq!(
            solve_ode_power_series(&singular, &var, &zero, 6),
            Err(HigherOrderOdeError::InvalidSeriesInput)
        );
    }

    #[test]
    fn airy_legendre_and_hermite_ordinary_series_have_normalized_initial_jets() {
        let var = Symbol::new("x");
        let x = Expr::symbol("x");
        let airy = [
            Expr::mul([Expr::integer(-1), x.clone()]),
            Expr::integer(0),
            Expr::integer(1),
        ];
        let legendre = [
            Expr::integer(6),
            Expr::mul([Expr::integer(-2), x.clone()]),
            Expr::add([
                Expr::integer(1),
                Expr::mul([Expr::integer(-1), power(&x, 2)]),
            ]),
        ];
        let hermite = [
            Expr::integer(6),
            Expr::mul([Expr::integer(-2), x.clone()]),
            Expr::integer(1),
        ];
        for operator in [airy, legendre, hermite] {
            let series = solve_ode_power_series(&operator, &var, &Expr::integer(0), 8).unwrap();
            assert_eq!(
                series.base_exponents(),
                &[Expr::integer(0), Expr::integer(1)]
            );
            for (index, basis) in series.basis().iter().enumerate() {
                assert!(basis.domain_conditions().is_empty());
                let polynomial = dense_polynomial(
                    &Polynomial::from_expr(basis).unwrap(),
                    &var,
                    HigherOrderOdeError::InvalidSeriesInput,
                )
                .unwrap();
                assert_eq!(
                    polynomial.coefficient(0),
                    BigRational::from_integer((1 - index).into())
                );
                assert_eq!(
                    polynomial.coefficient(1),
                    BigRational::from_integer(index.into())
                );
                let residual = apply_operator(&operator, basis, &var);
                assert_valuation(&residual, &var, (6 + index) as i32);
            }
        }
    }

    #[test]
    fn bessel_double_and_integer_separated_roots_have_certified_single_log_series() {
        let var = Symbol::new("x");
        let x = Expr::symbol("x");
        let ln = Expr::apply("log", [x.clone()]);
        let freeze = HashMap::from([(ln, Expr::symbol("L"))]);
        for nu in [0, 1, 2] {
            let operator = [
                Expr::add([power(&x, 2), Expr::integer(-nu * nu)]),
                x.clone(),
                power(&x, 2),
            ];
            let series = solve_ode_power_series(&operator, &var, &Expr::integer(0), 8).unwrap();
            assert_eq!(
                series.base_exponents(),
                &[Expr::integer(-nu), Expr::integer(nu)]
            );
            let logarithmic = usize::from(nu == 0);
            for (index, basis) in series.basis().iter().enumerate() {
                assert_eq!(basis.to_string().contains("log("), index == logarithmic);
                let residual =
                    substitute(&apply_operator(&operator, basis, &var), &freeze).unwrap();
                let leading_exponent = if index == 0 { -nu } else { nu };
                assert_valuation(&residual, &var, 8 + leading_exponent);
            }
        }
    }

    #[test]
    fn a_shifted_ordinary_point_preserves_rational_coefficient_domains() {
        let var = Symbol::new("x");
        let center = Expr::rational(1, 2).unwrap();
        let t = Expr::add([Expr::symbol("x"), Expr::rational(-1, 2).unwrap()]);
        let coefficient = Expr::pow(t.clone(), -1).unwrap();
        let series = solve_ode_power_series(
            &[Expr::integer(0), Expr::integer(0), coefficient.clone()],
            &var,
            &center,
            4,
        )
        .unwrap();
        for (basis, expected) in series.basis().iter().zip([Expr::integer(1), t]) {
            assert_eq!(
                basis,
                &expected.with_conditions(coefficient.domain_conditions().iter().cloned())
            );
        }
    }

    #[test]
    fn irregular_points_and_nonlinear_arguments_are_rejected() {
        let x = Expr::symbol("x");
        let var = Symbol::new("x");
        let series = solve_ode_power_series(
            &[Expr::integer(0), Expr::integer(1), power(&x, 2)],
            &var,
            &Expr::integer(0),
            4,
        );
        assert_eq!(series, Err(HigherOrderOdeError::IrregularSingularPoint));
        let constant = solve_nth_order_constant_ode(
            &[Expr::integer(0), Expr::integer(1)],
            &Expr::apply("exp", [power(&x, 2)]),
            &Symbol::new("y"),
            &var,
        );
        assert_eq!(constant, Err(HigherOrderOdeError::UnsupportedForcing));
    }

    fn power(base: &Expr, degree: i32) -> Expr {
        Expr::pow(base.clone(), degree).unwrap()
    }

    fn apply_operator(operator: &[Expr], solution: &Expr, var: &Symbol) -> Expr {
        let mut derivative = solution.clone();
        let mut terms = Vec::new();
        for (order, coefficient) in operator.iter().enumerate() {
            if order != 0 {
                derivative = differentiate(&derivative, var).unwrap();
            }
            terms.push(Expr::mul([coefficient.clone(), derivative.clone()]));
        }
        Expr::add(terms)
    }

    fn assert_zero(residual: &Expr) {
        assert!(
            RationalFunction::from_expr_algebraic(residual)
                .unwrap()
                .numerator()
                .is_zero(),
            "{residual}"
        );
    }

    fn assert_valuation(residual: &Expr, var: &Symbol, minimum: i32) {
        let rational = RationalFunction::from_expr_algebraic(residual).unwrap();
        let valuation = |polynomial: &Polynomial| {
            let position = polynomial
                .variables()
                .iter()
                .position(|symbol| symbol == var);
            polynomial
                .terms()
                .map(|(monomial, _)| position.map_or(0, |i| monomial[i] as i32))
                .min()
        };
        if let Some(numerator) = valuation(rational.numerator()) {
            assert!(
                numerator - valuation(rational.denominator()).unwrap() >= minimum,
                "{residual}"
            );
        }
    }
}
