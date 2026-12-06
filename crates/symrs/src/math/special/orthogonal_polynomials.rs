//! Exact classical orthogonal polynomials with bounded degree.
//!
//! Coefficients are generated exactly from the classical recurrence and coefficient formulas.
//! Exact integration of Legendre coefficient products provides the L2 inner
//! product on [-1, 1], while callers can use the existing differentiation API
//! for each family's differential equation, recurrence, and orthogonality.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};
use thiserror::Error;

use crate::{Expr, ExprError, Symbol, substitute};

/// Largest degree supported by the exact orthogonal-polynomial routines.
pub const MAX_LEGENDRE_DEGREE: usize = 32;

/// Errors returned by bounded exact orthogonal-polynomial operations.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum OrthogonalPolynomialError {
    /// The requested polynomial exceeds the documented exact-work bound.
    #[error("orthogonal polynomial degree {requested} exceeds the supported maximum {maximum}")]
    DegreeLimitExceeded { requested: usize, maximum: usize },
    /// The requested degree is not an exact integer.
    #[error("orthogonal polynomial degree {degree} is not an exact integer")]
    NonIntegerDegree { degree: Expr },
    /// A symbolic degree is only supported at the Legendre endpoint x = 1.
    #[error("symbolic orthogonal polynomial degree {degree} is not supported here")]
    SymbolicDegree { degree: Expr },
    /// An exact expression constructor rejected a generated polynomial term.
    #[error(transparent)]
    Expression(#[from] ExprError),
}

/// Constructs the Legendre polynomial P_degree as an exact expression in variable.
///
/// Coefficients are rational and satisfy P_0 = 1, P_1 = x, and
/// (n+1)P_(n+1) = (2n+1)xP_n - nP_(n-1). Degrees through
/// MAX_LEGENDRE_DEGREE are supported.
pub fn legendre_polynomial(
    degree: usize,
    variable: &Symbol,
) -> Result<Expr, OrthogonalPolynomialError> {
    let coefficients = legendre_coefficients(degree)?;
    polynomial_expression(&coefficients, variable)
}

/// Evaluates the Legendre polynomial P_degree at an exact expression.
///
/// The coefficient form is substituted at the argument, so the result is
/// the expanded polynomial value rather than an unevaluated recurrence nest.
pub fn legendre_polynomial_at(
    degree: usize,
    argument: Expr,
) -> Result<Expr, OrthogonalPolynomialError> {
    let variable = Symbol::new("x");
    let polynomial = legendre_polynomial(degree, &variable)?;
    let bindings = [(Expr::symbol(variable.name()), argument.clone())]
        .into_iter()
        .collect();
    let value = substitute(&polynomial, &bindings)?;
    Ok(value.with_conditions(argument.domain_conditions().iter().cloned()))
}

/// Constructs a Legendre value for an exact degree expression.
///
/// Exact nonnegative integer degrees within the supported bound evaluate
/// through the recurrence. A symbolic degree is accepted only at x = 1,
/// where P_degree(1) = 1 for every degree; other symbolic degrees fail
/// rather than returning an unsupported opaque head.
pub fn legendre_p_value(degree: &Expr, argument: Expr) -> Result<Expr, OrthogonalPolynomialError> {
    if let Some(value) = degree.as_rational() {
        if !value.denom().is_one() {
            return Err(OrthogonalPolynomialError::NonIntegerDegree {
                degree: degree.clone(),
            });
        }
        let Some(integer) = value.numer().to_u32() else {
            return Err(OrthogonalPolynomialError::DegreeLimitExceeded {
                requested: value.numer().to_usize().unwrap_or(usize::MAX),
                maximum: MAX_LEGENDRE_DEGREE,
            });
        };
        let value = legendre_polynomial_at(integer as usize, argument)?;
        return Ok(value.with_conditions(degree.domain_conditions().iter().cloned()));
    }

    if argument
        .as_rational()
        .is_some_and(|value| value == &BigRational::one())
    {
        return Ok(Expr::integer(1).with_conditions(
            argument
                .domain_conditions()
                .iter()
                .chain(degree.domain_conditions())
                .cloned(),
        ));
    }
    Err(OrthogonalPolynomialError::SymbolicDegree {
        degree: degree.clone(),
    })
}

/// Returns the exact integral of P_left_degree(x) P_right_degree(x) on [-1, 1].
///
/// The coefficient polynomials are integrated termwise using the exact moments
/// of x^k. Thus the result is zero for unequal degrees and 2/(2n+1) for equal
/// degree n, throughout the supported degree range.
pub fn legendre_inner_product(
    left_degree: usize,
    right_degree: usize,
) -> Result<BigRational, OrthogonalPolynomialError> {
    let left = legendre_coefficients(left_degree)?;
    let right = legendre_coefficients(right_degree)?;
    let mut integral = BigRational::zero();

    for (left_power, left_coefficient) in left.iter().enumerate() {
        for (right_power, right_coefficient) in right.iter().enumerate() {
            let power = left_power + right_power;
            if power % 2 == 0 {
                let moment = BigRational::new(BigInt::from(2), BigInt::from(power + 1));
                integral += left_coefficient * right_coefficient * moment;
            }
        }
    }

    Ok(integral)
}

/// Constructs the Chebyshev polynomial of the first kind T_degree as an exact
/// expression in variable.
///
/// Coefficients are rational and satisfy T_0 = 1, T_1 = x, and
/// T_(n+1) = 2xT_n - T_(n-1). Degrees through MAX_LEGENDRE_DEGREE are
/// supported.
pub fn chebyshev_t_polynomial(
    degree: usize,
    variable: &Symbol,
) -> Result<Expr, OrthogonalPolynomialError> {
    let coefficients = chebyshev_t_coefficients(degree)?;
    polynomial_expression(&coefficients, variable)
}

/// Constructs the Chebyshev polynomial of the second kind U_degree as an exact
/// expression in variable.
///
/// Coefficients are rational and satisfy U_0 = 1, U_1 = 2x, and
/// U_(n+1) = 2xU_n - U_(n-1). Degrees through MAX_LEGENDRE_DEGREE are
/// supported.
pub fn chebyshev_u_polynomial(
    degree: usize,
    variable: &Symbol,
) -> Result<Expr, OrthogonalPolynomialError> {
    let coefficients = chebyshev_u_coefficients(degree)?;
    polynomial_expression(&coefficients, variable)
}

/// Constructs the physicists' Hermite polynomial H_degree as an exact
/// expression in variable.
///
/// Coefficients are rational and satisfy H_0 = 1, H_1 = 2x, and
/// H_(n+1) = 2xH_n - 2nH_(n-1). Degrees through MAX_LEGENDRE_DEGREE are
/// supported.
pub fn hermite_h_polynomial(
    degree: usize,
    variable: &Symbol,
) -> Result<Expr, OrthogonalPolynomialError> {
    let coefficients = hermite_h_coefficients(degree)?;
    polynomial_expression(&coefficients, variable)
}

/// Constructs the probabilists' Hermite polynomial He_degree as an exact
/// expression in variable.
///
/// Coefficients are rational and satisfy He_0 = 1, He_1 = x, and
/// He_(n+1) = xHe_n - nHe_(n-1). Degrees through MAX_LEGENDRE_DEGREE are
/// supported.
pub fn hermite_he_polynomial(
    degree: usize,
    variable: &Symbol,
) -> Result<Expr, OrthogonalPolynomialError> {
    let coefficients = hermite_he_coefficients(degree)?;
    polynomial_expression(&coefficients, variable)
}

/// Constructs the Laguerre polynomial L_degree as an exact expression in
/// variable.
///
/// Coefficients are rational and satisfy L_0 = 1, L_1 = 1 - x, and
/// (n+1)L_(n+1) = (2n+1-x)L_n - nL_(n-1). Degrees through
/// MAX_LEGENDRE_DEGREE are supported.
pub fn laguerre_l_polynomial(
    degree: usize,
    variable: &Symbol,
) -> Result<Expr, OrthogonalPolynomialError> {
    check_degree(degree)?;
    let coefficients = laguerre_coefficients(degree, &BigRational::zero());
    polynomial_expression(&coefficients, variable)
}

/// Constructs the associated Laguerre polynomial L_degree^(alpha) as an exact
/// expression in variable.
///
/// The coefficient recurrence is
/// (n+1)L_(n+1)^(alpha) = (2n+1+alpha-x)L_n^(alpha) - (n+alpha)L_(n-1)^(alpha).
/// alpha may be symbolic; an exact rational alpha is folded into the rational
/// coefficients. Degrees through MAX_LEGENDRE_DEGREE are supported.
pub fn associated_laguerre_polynomial(
    degree: usize,
    alpha: &Expr,
    variable: &Symbol,
) -> Result<Expr, OrthogonalPolynomialError> {
    check_degree(degree)?;
    let expression = if let Some(value) = alpha.as_rational() {
        polynomial_expression(&laguerre_coefficients(degree, value), variable)?
    } else {
        symbolic_laguerre_expression(degree, alpha, variable)?
    };
    Ok(expression.with_conditions(alpha.domain_conditions().iter().cloned()))
}

fn three_term_coefficients(
    degree: usize,
    first_coefficient: &BigRational,
    current_scale: &BigRational,
    previous_scale: impl Fn(usize) -> BigRational,
) -> Result<Vec<BigRational>, OrthogonalPolynomialError> {
    check_degree(degree)?;
    let mut previous = vec![BigRational::one()];
    if degree == 0 {
        return Ok(previous);
    }

    let mut current = vec![BigRational::zero(), first_coefficient.clone()];
    for n in 1..degree {
        let mut next = vec![BigRational::zero(); current.len() + 1];
        for (power, coefficient) in current.iter().enumerate() {
            next[power + 1] += coefficient * current_scale;
        }
        let scale = previous_scale(n);
        for (power, coefficient) in previous.iter().enumerate() {
            next[power] -= coefficient * &scale;
        }
        previous = current;
        current = next;
    }
    Ok(current)
}

fn chebyshev_t_coefficients(degree: usize) -> Result<Vec<BigRational>, OrthogonalPolynomialError> {
    three_term_coefficients(
        degree,
        &BigRational::one(),
        &BigRational::from_integer(BigInt::from(2)),
        |_| BigRational::one(),
    )
}

fn chebyshev_u_coefficients(degree: usize) -> Result<Vec<BigRational>, OrthogonalPolynomialError> {
    let two = BigRational::from_integer(BigInt::from(2));
    three_term_coefficients(degree, &two, &two, |_| BigRational::one())
}

fn hermite_h_coefficients(degree: usize) -> Result<Vec<BigRational>, OrthogonalPolynomialError> {
    let two = BigRational::from_integer(BigInt::from(2));
    three_term_coefficients(degree, &two, &two, |n| {
        BigRational::from_integer(BigInt::from(2 * n))
    })
}

fn hermite_he_coefficients(degree: usize) -> Result<Vec<BigRational>, OrthogonalPolynomialError> {
    three_term_coefficients(degree, &BigRational::one(), &BigRational::one(), |n| {
        BigRational::from_integer(BigInt::from(n))
    })
}

// For c_k = [x^k] L_n^(alpha), start at c_n = (-1)^n/n! and use
// c_(k-1) = -k (alpha + k) c_k / (n-k+1). This never divides by alpha + k.
fn laguerre_coefficients(degree: usize, alpha: &BigRational) -> Vec<BigRational> {
    let mut coefficient = laguerre_leading_coefficient(degree);
    let mut coefficients = Vec::with_capacity(degree + 1);
    for power in (1..=degree).rev() {
        coefficients.push(coefficient.clone());
        coefficient *= laguerre_step_scale(degree, power) * (alpha + BigInt::from(power));
    }
    coefficients.push(coefficient);
    coefficients.reverse();
    coefficients
}

fn symbolic_laguerre_expression(
    degree: usize,
    alpha: &Expr,
    variable: &Symbol,
) -> Result<Expr, OrthogonalPolynomialError> {
    let powers = |base: &Expr| {
        let mut powers = Vec::with_capacity(degree + 1);
        powers.push(Expr::integer(1));
        for power in 1..=degree {
            powers.push(Expr::pow(base.clone(), BigInt::from(power))?);
        }
        Ok::<_, ExprError>(powers)
    };
    let x_powers = powers(&Expr::symbol(variable.name()))?;
    let alpha_powers = powers(alpha)?;
    let mut terms = Vec::with_capacity((degree + 1) * (degree + 2) / 2);
    let mut scale = laguerre_leading_coefficient(degree);
    let mut alpha_coefficients = vec![BigInt::one()];
    for power in (0..=degree).rev() {
        for (alpha_power, coefficient) in alpha_coefficients.iter().enumerate() {
            terms.push(Expr::mul([
                Expr::from_rational(&scale * coefficient)?,
                alpha_powers[alpha_power].clone(),
                x_powers[power].clone(),
            ]));
        }
        if power == 0 {
            break;
        }

        scale *= laguerre_step_scale(degree, power);
        let offset = BigInt::from(power);
        alpha_coefficients.push(BigInt::zero());
        for index in (1..alpha_coefficients.len()).rev() {
            alpha_coefficients[index] =
                &alpha_coefficients[index] * &offset + &alpha_coefficients[index - 1];
        }
        alpha_coefficients[0] *= offset;
    }
    Ok(Expr::add(terms))
}

fn laguerre_leading_coefficient(degree: usize) -> BigRational {
    let sign = if degree.is_multiple_of(2) { 1 } else { -1 };
    BigRational::new(BigInt::from(sign), (1..=degree).map(BigInt::from).product())
}

fn laguerre_step_scale(degree: usize, power: usize) -> BigRational {
    BigRational::new(-BigInt::from(power), BigInt::from(degree - power + 1))
}

fn check_degree(degree: usize) -> Result<(), OrthogonalPolynomialError> {
    if degree > MAX_LEGENDRE_DEGREE {
        return Err(OrthogonalPolynomialError::DegreeLimitExceeded {
            requested: degree,
            maximum: MAX_LEGENDRE_DEGREE,
        });
    }
    Ok(())
}

fn legendre_coefficients(degree: usize) -> Result<Vec<BigRational>, OrthogonalPolynomialError> {
    check_degree(degree)?;

    let mut previous = vec![BigRational::one()];
    if degree == 0 {
        return Ok(previous);
    }

    let mut current = vec![BigRational::zero(), BigRational::one()];
    for n in 1..degree {
        let denominator = BigInt::from(n + 1);
        let current_scale = BigRational::new(BigInt::from(2 * n + 1), denominator.clone());
        let previous_scale = BigRational::new(BigInt::from(n), denominator);
        let mut next = vec![BigRational::zero(); current.len() + 1];

        for (power, coefficient) in current.iter().enumerate() {
            next[power + 1] += coefficient * &current_scale;
        }
        for (power, coefficient) in previous.iter().enumerate() {
            next[power] -= coefficient * &previous_scale;
        }

        previous = current;
        current = next;
    }

    Ok(current)
}

fn polynomial_expression(
    coefficients: &[BigRational],
    variable: &Symbol,
) -> Result<Expr, OrthogonalPolynomialError> {
    let variable = Expr::symbol(variable.name());
    let mut terms = Vec::with_capacity(coefficients.len());

    for (power, coefficient) in coefficients.iter().enumerate() {
        if coefficient.is_zero() {
            continue;
        }
        terms.push(polynomial_term(coefficient, power, &variable)?);
    }

    Ok(Expr::add(terms))
}

fn polynomial_term(
    coefficient: &BigRational,
    power: usize,
    variable: &Expr,
) -> Result<Expr, ExprError> {
    let coefficient = Expr::from_rational(coefficient.clone())?;
    if power == 0 {
        Ok(coefficient)
    } else {
        Ok(Expr::mul([
            coefficient,
            Expr::pow(variable.clone(), BigInt::from(power))?,
        ]))
    }
}

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;
    use num_rational::BigRational;
    use num_traits::Zero;

    use super::{
        MAX_LEGENDRE_DEGREE, OrthogonalPolynomialError, associated_laguerre_polynomial,
        legendre_inner_product, legendre_p_value, legendre_polynomial, legendre_polynomial_at,
    };
    use crate::math::{RationalFunction, differentiate};
    use crate::{DomainCondition, Expr, Symbol};

    fn rational(numerator: i64, denominator: i64) -> Expr {
        Expr::rational(numerator, denominator).expect("nonzero denominator")
    }

    fn assert_rational_function_zero(expression: &Expr) {
        let rational =
            RationalFunction::from_expr_algebraic(expression).expect("exact polynomial expression");
        assert!(rational.is_zero(), "nonzero residual: {expression}");
    }

    #[test]
    fn low_degree_legendre_values_are_exact() {
        let x = Expr::symbol("x");
        let variable = Symbol::new("x");
        let x_squared = Expr::pow(x.clone(), 2).expect("x squared");
        let x_cubed = Expr::pow(x.clone(), 3).expect("x cubed");

        assert_eq!(legendre_polynomial(0, &variable).unwrap(), Expr::integer(1));
        assert_eq!(legendre_polynomial(1, &variable).unwrap(), x.clone());
        assert_eq!(
            legendre_polynomial(2, &variable).unwrap(),
            Expr::add([
                rational(-1, 2),
                Expr::mul([rational(3, 2), x_squared.clone()]),
            ])
        );
        assert_eq!(
            legendre_polynomial(3, &variable).unwrap(),
            Expr::add([
                Expr::mul([rational(-3, 2), x.clone()]),
                Expr::mul([rational(5, 2), x_cubed]),
            ])
        );
    }

    #[test]
    fn three_term_recurrence_is_exact_through_the_degree_bound() {
        let variable = Symbol::new("x");
        let x = Expr::symbol("x");

        for n in 1..MAX_LEGENDRE_DEGREE {
            let previous = legendre_polynomial(n - 1, &variable).unwrap();
            let current = legendre_polynomial(n, &variable).unwrap();
            let next = legendre_polynomial(n + 1, &variable).unwrap();
            let lhs = Expr::mul([Expr::integer((n + 1) as i64), next]);
            let rhs = Expr::add([
                Expr::mul([Expr::integer((2 * n + 1) as i64), x.clone(), current]),
                Expr::mul([Expr::integer(-(n as i64)), previous]),
            ]);
            assert_rational_function_zero(&Expr::add([lhs, Expr::mul([Expr::integer(-1), rhs])]));
        }
    }

    #[test]
    fn exact_inner_products_verify_orthogonality_for_all_supported_degrees() {
        for left in 0..=MAX_LEGENDRE_DEGREE {
            for right in 0..=MAX_LEGENDRE_DEGREE {
                let expected = if left == right {
                    BigRational::new(BigInt::from(2), BigInt::from(2 * left + 1))
                } else {
                    BigRational::zero()
                };
                assert_eq!(
                    legendre_inner_product(left, right).unwrap(),
                    expected,
                    "inner product P_{left}, P_{right}"
                );
            }
        }
    }

    #[test]
    fn derivative_identity_and_legendre_ode_hold_exactly() {
        let variable = Symbol::new("x");
        let x = Expr::symbol("x");
        let x_squared = Expr::pow(x.clone(), 2).unwrap();
        let one_minus_x_squared =
            Expr::add([Expr::integer(1), Expr::mul([Expr::integer(-1), x_squared])]);

        for degree in 0..=MAX_LEGENDRE_DEGREE {
            let polynomial = legendre_polynomial(degree, &variable).unwrap();
            let first_derivative = differentiate(&polynomial, &variable).unwrap();
            let second_derivative = differentiate(&first_derivative, &variable).unwrap();
            let ode_residual = Expr::add([
                Expr::mul([one_minus_x_squared.clone(), second_derivative]),
                Expr::mul([Expr::integer(-2), x.clone(), first_derivative.clone()]),
                Expr::mul([
                    Expr::integer((degree * (degree + 1)) as i64),
                    polynomial.clone(),
                ]),
            ]);
            assert_rational_function_zero(&ode_residual);

            if degree > 0 {
                let previous = legendre_polynomial(degree - 1, &variable).unwrap();
                let derivative_lhs = Expr::mul([one_minus_x_squared.clone(), first_derivative]);
                let derivative_rhs = Expr::mul([
                    Expr::integer(degree as i64),
                    Expr::add([
                        previous,
                        Expr::mul([Expr::integer(-1), x.clone(), polynomial]),
                    ]),
                ]);
                assert_rational_function_zero(&Expr::add([
                    derivative_lhs,
                    Expr::mul([Expr::integer(-1), derivative_rhs]),
                ]));
            }
        }
    }

    #[test]
    fn requests_above_the_bound_fail_explicitly() {
        let requested = MAX_LEGENDRE_DEGREE + 1;
        let variable = Symbol::new("x");
        assert_eq!(
            legendre_polynomial(requested, &variable),
            Err(OrthogonalPolynomialError::DegreeLimitExceeded {
                requested,
                maximum: MAX_LEGENDRE_DEGREE,
            })
        );
        assert_eq!(
            legendre_inner_product(0, requested),
            Err(OrthogonalPolynomialError::DegreeLimitExceeded {
                requested,
                maximum: MAX_LEGENDRE_DEGREE,
            })
        );
    }

    #[test]
    fn associated_laguerre_handles_negative_integer_alpha() {
        let variable = Symbol::new("x");
        let x = Expr::symbol("x");
        assert_eq!(
            associated_laguerre_polynomial(3, &Expr::integer(-2), &variable).unwrap(),
            Expr::add([
                Expr::mul([rational(1, 2), Expr::pow(x.clone(), 2).unwrap()]),
                Expr::mul([rational(-1, 6), Expr::pow(x, 3).unwrap()]),
            ]),
        );
    }

    #[test]
    fn associated_laguerre_preserves_guarded_rational_alpha_conditions() {
        let variable = Symbol::new("x");
        let x = Expr::symbol("x");
        let condition = DomainCondition::NonZero(x.clone());
        let alpha = rational(1, 2).with_domain_condition(condition.clone());
        let expected = Expr::add([
            rational(15, 8),
            Expr::mul([rational(-5, 2), x.clone()]),
            Expr::mul([rational(1, 2), Expr::pow(x, 2).unwrap()]),
        ]);
        for (degree, polynomial) in [(0, Expr::integer(1)), (2, expected)] {
            let actual = associated_laguerre_polynomial(degree, &alpha, &variable).unwrap();
            assert_eq!(actual, polynomial.with_domain_condition(condition.clone()));
        }
    }
    #[test]
    fn legendre_symbolic_degree_at_one_is_exact() {
        let n = Expr::symbol("n");
        assert_eq!(
            legendre_p_value(&n, Expr::integer(1)).unwrap(),
            Expr::integer(1)
        );
        assert_eq!(
            legendre_p_value(&Expr::integer(3), rational(1, 2)).unwrap(),
            rational(-7, 16)
        );
        assert_eq!(
            legendre_polynomial_at(3, Expr::symbol("x")).unwrap(),
            Expr::add([
                Expr::mul([rational(5, 2), Expr::pow(Expr::symbol("x"), 3).unwrap(),]),
                Expr::mul([rational(-3, 2), Expr::symbol("x")]),
            ])
        );
        let guard = DomainCondition::predicate("test::legendre_degree", [n.clone()]);
        let guarded_symbolic = legendre_p_value(
            &n.clone().with_domain_condition(guard.clone()),
            Expr::integer(1),
        )
        .unwrap();
        assert!(guarded_symbolic.domain_conditions().contains(&guard));
        let guarded_integer = legendre_p_value(
            &Expr::integer(3).with_domain_condition(guard.clone()),
            rational(1, 2),
        )
        .unwrap();
        assert!(guarded_integer.domain_conditions().contains(&guard));
        assert!(matches!(
            legendre_p_value(&n, Expr::symbol("x")),
            Err(OrthogonalPolynomialError::SymbolicDegree { .. })
        ));
    }
}
