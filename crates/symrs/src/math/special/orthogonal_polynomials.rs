//! Exact classical orthogonal polynomials.
//!
//! Coefficient recurrences build each requested degree directly. The Legendre
//! inner product uses the exact orthogonality identity on [-1, 1].

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};
use thiserror::Error;

use crate::{Expr, ExprError, Symbol};

/// Largest degree for which a dense array of n+1 term handles is addressable.
pub const MAX_LEGENDRE_DEGREE: usize = isize::MAX as usize / size_of::<Expr>() - 1;

/// Errors returned by exact orthogonal-polynomial operations.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum OrthogonalPolynomialError {
    #[error(transparent)]
    Cancelled(#[from] crate::Cancelled),
    #[error("cannot reserve storage for polynomial terms")]
    Allocation,
    /// The requested polynomial cannot be indexed.
    #[error("orthogonal polynomial degree {requested} exceeds the supported maximum {maximum}")]
    DegreeLimitExceeded { requested: usize, maximum: usize },
    #[error("orthogonal polynomial degree {degree} is outside the nonnegative index range")]
    InvalidDegreeIndex { degree: BigInt },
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
/// (n+1)P_(n+1) = (2n+1)xP_n - nP_(n-1).
pub fn legendre_polynomial(
    degree: usize,
    variable: &Symbol,
) -> Result<Expr, OrthogonalPolynomialError> {
    legendre_polynomial_at(degree, Expr::symbol(variable.name()))
}

/// Evaluates the Legendre polynomial P_degree at an exact expression.
///
/// Emits only powers with the parity of the requested degree, without a
/// temporary substitution variable or a nested expression recurrence.
pub fn legendre_polynomial_at(
    degree: usize,
    argument: Expr,
) -> Result<Expr, OrthogonalPolynomialError> {
    parity_polynomial(
        degree,
        &argument,
        || {
            // The leading coefficient is binom(2n,n) / 2^n.
            let mut leading = BigInt::one();
            for k in 1..=degree {
                crate::check_cancelled()?;
                leading = leading * (degree + k) / k;
            }
            Ok((leading, BigInt::one() << degree))
        },
        |p| BigInt::from(degree - p + 2) * (degree + p - 1),
    )
}

/// Constructs a Legendre value for an exact degree expression.
///
/// Exact nonnegative integer degrees evaluate through the recurrence.
/// A symbolic degree is accepted only at x = 1,
/// where P_degree(1) = 1 for every degree; other symbolic degrees fail
/// rather than returning an unsupported opaque head.
pub fn legendre_p_value(degree: &Expr, argument: Expr) -> Result<Expr, OrthogonalPolynomialError> {
    if let Some(value) = degree.as_rational() {
        if !value.denom().is_one() {
            return Err(OrthogonalPolynomialError::NonIntegerDegree {
                degree: degree.clone(),
            });
        }
        let Some(integer) = value.numer().to_usize() else {
            return Err(OrthogonalPolynomialError::InvalidDegreeIndex {
                degree: value.numer().clone(),
            });
        };
        let value = legendre_polynomial_at(integer, argument)?;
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
/// Orthogonality gives zero for unequal degrees and 2/(2n+1) for equal degree n.
pub fn legendre_inner_product(
    left_degree: usize,
    right_degree: usize,
) -> Result<BigRational, OrthogonalPolynomialError> {
    Ok(if left_degree == right_degree {
        BigRational::new(BigInt::from(2), BigInt::from(left_degree) * 2 + 1)
    } else {
        BigRational::zero()
    })
}

/// Constructs the Chebyshev polynomial of the first kind T_degree as an exact
/// expression in variable.
///
/// Coefficients are rational and satisfy T_0 = 1, T_1 = x, and
/// T_(n+1) = 2xT_n - T_(n-1).
pub fn chebyshev_t_polynomial(
    degree: usize,
    variable: &Symbol,
) -> Result<Expr, OrthogonalPolynomialError> {
    parity_polynomial(
        degree,
        &Expr::symbol(variable.name()),
        || Ok((BigInt::one() << degree.saturating_sub(1), BigInt::one())),
        |p| BigInt::from(degree - p + 2) * (degree + p - 2),
    )
}

/// Constructs the Chebyshev polynomial of the second kind U_degree as an exact
/// expression in variable.
///
/// Coefficients are rational and satisfy U_0 = 1, U_1 = 2x, and
/// U_(n+1) = 2xU_n - U_(n-1).
pub fn chebyshev_u_polynomial(
    degree: usize,
    variable: &Symbol,
) -> Result<Expr, OrthogonalPolynomialError> {
    parity_polynomial(
        degree,
        &Expr::symbol(variable.name()),
        || Ok((BigInt::one() << degree, BigInt::one())),
        |p| BigInt::from(degree - p + 2) * (degree + p),
    )
}

/// Constructs the physicists' Hermite polynomial H_degree as an exact
/// expression in variable.
///
/// Coefficients are rational and satisfy H_0 = 1, H_1 = 2x, and
/// H_(n+1) = 2xH_n - 2nH_(n-1).
pub fn hermite_h_polynomial(
    degree: usize,
    variable: &Symbol,
) -> Result<Expr, OrthogonalPolynomialError> {
    parity_polynomial(
        degree,
        &Expr::symbol(variable.name()),
        || Ok((BigInt::one() << degree, BigInt::one())),
        |p| BigInt::from(2 * (degree - p + 2)),
    )
}

/// Constructs the probabilists' Hermite polynomial He_degree as an exact
/// expression in variable.
///
/// Coefficients are rational and satisfy He_0 = 1, He_1 = x, and
/// He_(n+1) = xHe_n - nHe_(n-1).
pub fn hermite_he_polynomial(
    degree: usize,
    variable: &Symbol,
) -> Result<Expr, OrthogonalPolynomialError> {
    parity_polynomial(
        degree,
        &Expr::symbol(variable.name()),
        || Ok((BigInt::one(), BigInt::one())),
        |p| BigInt::from(degree - p + 2),
    )
}

/// Constructs the Laguerre polynomial L_degree as an exact expression in
/// variable.
///
/// Coefficients are rational and satisfy L_0 = 1, L_1 = 1 - x, and
/// (n+1)L_(n+1) = (2n+1-x)L_n - nL_(n-1).
pub fn laguerre_l_polynomial(
    degree: usize,
    variable: &Symbol,
) -> Result<Expr, OrthogonalPolynomialError> {
    check_degree(degree)?;
    laguerre_expression(degree, &BigRational::zero(), variable)
}

/// Constructs the associated Laguerre polynomial L_degree^(alpha) as an exact
/// expression in variable.
///
/// The coefficient recurrence is
/// (n+1)L_(n+1)^(alpha) = (2n+1+alpha-x)L_n^(alpha) - (n+alpha)L_(n-1)^(alpha).
/// alpha may be symbolic; an exact rational alpha is folded into the rational
/// coefficients.
pub fn associated_laguerre_polynomial(
    degree: usize,
    alpha: &Expr,
    variable: &Symbol,
) -> Result<Expr, OrthogonalPolynomialError> {
    check_degree(degree)?;
    let expression = if let Some(value) = alpha.as_rational() {
        laguerre_expression(degree, value, variable)?
    } else {
        symbolic_laguerre_expression(degree, alpha, variable)?
    };
    Ok(expression.with_conditions(alpha.domain_conditions().iter().cloned()))
}

/// Constructs C_n^λ(x) for an exact, possibly symbolic, λ and argument.
/// The rising factorial runs forwards so zero and negative integral λ need no guards.
pub fn gegenbauer_c(n: usize, lam: &Expr, x: &Expr) -> Result<Expr, OrthogonalPolynomialError> {
    check_degree(n)?;
    // [x^p] = (-1)^k 2^p (λ)_(n-k) / (k! p!), where p = n - 2k.
    let k = n / 2;
    let mut terms = polynomial_buffer(k + 1)?;
    let mut factors = polynomial_buffer(n - k + 2)?;
    factors.push(Expr::from_rational(signed_inverse_factorial(k)?)?);
    factors.push(Expr::integer(1 << (n % 2)));
    for i in 0..n - k {
        crate::check_cancelled()?;
        factors.push(Expr::add([lam.clone(), Expr::integer(i)]));
    }
    let mut coefficient = Expr::mul(factors);
    for k in (0..=k).rev() {
        crate::check_cancelled()?;
        let power = n - 2 * k;
        terms.push(monomial(coefficient.clone(), power, x)?);
        if k != 0 {
            coefficient = Expr::mul([
                coefficient,
                Expr::rational(-BigInt::from(k) * 4, BigInt::from(power + 1) * (power + 2))?,
                Expr::add([lam.clone(), Expr::integer(n - k)]),
            ]);
        }
    }
    Ok(Expr::add(terms).with_conditions(
        lam.domain_conditions()
            .iter()
            .chain(x.domain_conditions())
            .cloned(),
    ))
}

/// Constructs P_n^(α,β)(x), normalized by P_n^(α,β)(1) = binom(n+α,n).
/// A finite Taylor series at 1 avoids poles in α, β or their sum, including
/// when specialization lowers the polynomial degree.
pub fn jacobi_p(
    n: usize,
    alpha: &Expr,
    beta: &Expr,
    x: &Expr,
) -> Result<Expr, OrthogonalPolynomialError> {
    check_degree(n)?;
    let value = if alpha.is_zero() && beta.is_zero() {
        legendre_polynomial_at(n, x.clone())?
    } else {
        jacobi_series(n, alpha, beta, x)?
    };
    Ok(value.with_conditions(
        [alpha, beta, x]
            .into_iter()
            .flat_map(Expr::domain_conditions)
            .cloned(),
    ))
}

// Coefficient of ((x-1)/2)^k: binom(n+α,n-k) (n+α+β+1)_k / k!.
fn jacobi_series(
    n: usize,
    alpha: &Expr,
    beta: &Expr,
    x: &Expr,
) -> Result<Expr, OrthogonalPolynomialError> {
    let mut binomials = polynomial_buffer(n + 1)?;
    binomials.push(Expr::integer(1));
    for i in 1..=n {
        crate::check_cancelled()?;
        binomials.push(Expr::mul([
            binomials[i - 1].clone(),
            Expr::add([alpha.clone(), Expr::integer(n + 1 - i)]),
            Expr::rational(1, i)?,
        ]));
    }
    let shifted_x = Expr::add([x.clone(), Expr::integer(-1)]);
    let mut scale = Expr::integer(1);
    let mut terms = polynomial_buffer(n + 1)?;
    for (k, binomial) in binomials.into_iter().rev().enumerate() {
        crate::check_cancelled()?;
        if k != 0 {
            scale = Expr::mul([
                scale,
                Expr::add([alpha.clone(), beta.clone(), Expr::integer(n + k)]),
                Expr::rational(1, 2 * k)?,
            ]);
        }
        terms.push(monomial(
            Expr::mul([binomial, scale.clone()]),
            k,
            &shifted_x,
        )?);
    }
    Ok(Expr::add(terms))
}

// In each family the differential equation determines c_(p-2) from c_p.
// A common denominator keeps every step integral and skips the opposite parity.
fn parity_polynomial(
    degree: usize,
    x: &Expr,
    leading: impl FnOnce() -> Result<(BigInt, BigInt), crate::Cancelled>,
    step_divisor: impl Fn(usize) -> BigInt,
) -> Result<Expr, OrthogonalPolynomialError> {
    check_degree(degree)?;
    let mut terms = polynomial_buffer(degree / 2 + 1)?;
    let (mut numerator, denominator) = leading()?;
    for power in (0..=degree).rev().step_by(2) {
        crate::check_cancelled()?;
        let coefficient = Expr::rational(numerator.clone(), denominator.clone())?;
        terms.push(monomial(coefficient, power, x)?);
        if power >= 2 {
            numerator = -numerator * power * (power - 1) / step_divisor(power);
        }
    }
    Ok(Expr::add(terms).with_conditions(x.domain_conditions().iter().cloned()))
}

fn monomial(coefficient: Expr, power: usize, x: &Expr) -> Result<Expr, ExprError> {
    if power == 0 || coefficient.is_zero() {
        return Ok(coefficient);
    }
    Ok(Expr::mul([coefficient, Expr::pow(x.clone(), power)?]))
}

// For c_k = [x^k] L_n^(alpha), start at c_n = (-1)^n/n! and use
// c_(k-1) = -k (alpha + k) c_k / (n-k+1). This never divides by alpha + k.
fn laguerre_expression(
    degree: usize,
    alpha: &BigRational,
    variable: &Symbol,
) -> Result<Expr, OrthogonalPolynomialError> {
    let variable = Expr::symbol(variable.name());
    let mut terms = polynomial_buffer(degree + 1)?;
    let mut coefficient = signed_inverse_factorial(degree)?;
    for power in (1..=degree).rev() {
        crate::check_cancelled()?;
        if coefficient.is_zero() {
            break;
        }
        terms.push(monomial(
            Expr::from_rational(coefficient.clone())?,
            power,
            &variable,
        )?);
        coefficient *= laguerre_step_scale(degree, power) * (alpha + BigInt::from(power));
    }
    terms.push(Expr::from_rational(coefficient)?);
    Ok(Expr::add(terms))
}

fn symbolic_laguerre_expression(
    degree: usize,
    alpha: &Expr,
    variable: &Symbol,
) -> Result<Expr, OrthogonalPolynomialError> {
    let count = (degree + 1)
        .checked_mul(degree + 2)
        .ok_or(OrthogonalPolynomialError::Allocation)?
        / 2;
    let mut terms = polynomial_buffer(count)?;
    let powers = |base: &Expr| {
        let mut powers = polynomial_buffer(degree + 1)?;
        powers.push(Expr::integer(1));
        for power in 1..=degree {
            crate::check_cancelled()?;
            powers.push(Expr::pow(base.clone(), BigInt::from(power))?);
        }
        Ok::<_, OrthogonalPolynomialError>(powers)
    };
    let x_powers = powers(&Expr::symbol(variable.name()))?;
    let alpha_powers = powers(alpha)?;
    let mut scale = signed_inverse_factorial(degree)?;
    let mut alpha_coefficients = polynomial_buffer(degree + 1)?;
    alpha_coefficients.push(BigInt::one());
    for power in (0..=degree).rev() {
        crate::check_cancelled()?;
        for (alpha_power, coefficient) in alpha_coefficients.iter().enumerate() {
            crate::check_cancelled()?;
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
            crate::check_cancelled()?;
            alpha_coefficients[index] =
                &alpha_coefficients[index] * &offset + &alpha_coefficients[index - 1];
        }
        alpha_coefficients[0] *= offset;
    }
    Ok(Expr::add(terms))
}

fn signed_inverse_factorial(degree: usize) -> Result<BigRational, crate::Cancelled> {
    let sign = if degree.is_multiple_of(2) { 1 } else { -1 };
    Ok(BigRational::new(
        BigInt::from(sign),
        super::factorial(degree)?,
    ))
}

fn laguerre_step_scale(degree: usize, power: usize) -> BigRational {
    BigRational::new(-BigInt::from(power), BigInt::from(degree - power + 1))
}

fn check_degree(degree: usize) -> Result<(), OrthogonalPolynomialError> {
    crate::check_cancelled()?;
    if degree > MAX_LEGENDRE_DEGREE {
        return Err(OrthogonalPolynomialError::DegreeLimitExceeded {
            requested: degree,
            maximum: MAX_LEGENDRE_DEGREE,
        });
    }
    Ok(())
}

fn polynomial_buffer<T>(capacity: usize) -> Result<Vec<T>, OrthogonalPolynomialError> {
    if capacity.saturating_mul(size_of::<T>()) > 1 << 30 {
        return Err(OrthogonalPolynomialError::Allocation);
    }
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(capacity)
        .map_err(|_| OrthogonalPolynomialError::Allocation)?;
    Ok(buffer)
}

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;
    use num_rational::BigRational;
    use num_traits::Zero;

    use super::{
        MAX_LEGENDRE_DEGREE, OrthogonalPolynomialError, associated_laguerre_polynomial,
        chebyshev_u_polynomial, gegenbauer_c, jacobi_p, legendre_inner_product, legendre_p_value,
        legendre_polynomial, legendre_polynomial_at,
    };
    use crate::math::{Polynomial, differentiate};
    use crate::{DomainCondition, Expr, Symbol, substitute};

    fn rational(numerator: i64, denominator: i64) -> Expr {
        Expr::rational(numerator, denominator).expect("nonzero denominator")
    }

    fn assert_polynomial_zero(expression: &Expr) {
        let polynomial = Polynomial::from_expr(expression).expect("exact polynomial expression");
        assert!(polynomial.is_zero(), "nonzero residual: {expression}");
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
    fn three_term_recurrence_is_exact_at_high_degrees() {
        let variable = Symbol::new("x");
        let x = Expr::symbol("x");

        for n in (1..32).chain([63, 127, 1024]) {
            let previous = legendre_polynomial(n - 1, &variable).unwrap();
            let current = legendre_polynomial(n, &variable).unwrap();
            let next = legendre_polynomial(n + 1, &variable).unwrap();
            let lhs = Expr::mul([Expr::integer((n + 1) as i64), next]);
            let rhs = Expr::add([
                Expr::mul([Expr::integer((2 * n + 1) as i64), x.clone(), current]),
                Expr::mul([Expr::integer(-(n as i64)), previous]),
            ]);
            assert_polynomial_zero(&Expr::add([lhs, Expr::mul([Expr::integer(-1), rhs])]));
        }
    }

    #[test]
    fn exact_inner_products_verify_orthogonality_even_at_machine_limits() {
        for left in (0..=1024).chain([usize::MAX]) {
            for right in (0..=1024).chain([usize::MAX]) {
                let expected = if left == right {
                    BigRational::new(2.into(), (BigInt::from(left) << 1usize) + 1)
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

        for degree in (0..=32).chain([64, 128, 1025]) {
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
            assert_polynomial_zero(&ode_residual);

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
                assert_polynomial_zero(&Expr::add([
                    derivative_lhs,
                    Expr::mul([Expr::integer(-1), derivative_rhs]),
                ]));
            }
        }
    }

    #[test]
    fn degree_256_matches_two_independent_specializations_and_endpoints() {
        let x = Expr::symbol("x");
        let n = 256;
        let legendre = legendre_p_value(&Expr::integer(n), x.clone()).unwrap();
        assert_eq!(legendre.children().len(), n / 2 + 1);
        assert_eq!(gegenbauer_c(n, &rational(1, 2), &x).unwrap(), legendre);
        assert_eq!(
            gegenbauer_c(n, &Expr::integer(1), &x).unwrap(),
            chebyshev_u_polynomial(n, &Symbol::new("x")).unwrap()
        );
        let bindings = [(x, Expr::integer(-1))].into_iter().collect();
        assert_eq!(substitute(&legendre, &bindings).unwrap(), Expr::integer(1));
        let endpoint =
            jacobi_p(n, &Expr::integer(2), &Expr::integer(1), &Expr::integer(-1)).unwrap();
        assert_eq!(endpoint, Expr::integer(n + 1));
    }

    #[test]
    fn degree_256_symbolic_parameters_specialize_to_integer_endpoints() {
        let a = Expr::symbol("a");
        let b = Expr::symbol("b");
        let x = Expr::symbol("x");
        let c = gegenbauer_c(256, &a, &x).unwrap();
        let p = jacobi_p(256, &a, &b, &x).unwrap();
        let bindings = [
            (a, Expr::integer(1)),
            (b, Expr::integer(2)),
            (x, Expr::integer(-1)),
        ]
        .into_iter()
        .collect();
        assert_eq!(substitute(&c, &bindings).unwrap(), Expr::integer(257));
        assert_eq!(
            substitute(&p, &bindings).unwrap(),
            Expr::integer(257 * 258 / 2)
        );
    }

    #[test]
    fn symbolic_parameters_specialize_without_spurious_singularities() {
        let a = Expr::symbol("a");
        let b = Expr::symbol("b");
        let x = Expr::symbol("x");
        let c = gegenbauer_c(5, &a, &x).unwrap();
        let p = jacobi_p(5, &a, &b, &x).unwrap();
        assert!(c.domain_conditions().is_empty());
        assert!(p.domain_conditions().is_empty());
        let bindings = [
            (a.clone(), rational(1, 2)),
            (b.clone(), rational(3, 2)),
            (x.clone(), rational(1, 3)),
        ]
        .into_iter()
        .collect();
        assert_eq!(
            substitute(&c, &bindings).unwrap(),
            legendre_polynomial_at(5, rational(1, 3)).unwrap()
        );
        assert_eq!(substitute(&p, &bindings).unwrap(), rational(3751, 6912));
        let negative = [
            (a.clone(), Expr::integer(-2)),
            (b.clone(), Expr::integer(-4)),
            (x.clone(), Expr::integer(1)),
        ]
        .into_iter()
        .collect();
        assert_eq!(substitute(&p, &negative).unwrap(), Expr::integer(0));
        assert_eq!(substitute(&c, &negative).unwrap(), Expr::integer(0));
        assert_eq!(
            jacobi_p(2, &Expr::integer(-1), &Expr::integer(-1), &Expr::integer(0)).unwrap(),
            rational(-1, 4)
        );
    }

    #[test]
    fn constant_values_preserve_all_parameter_and_argument_guards() {
        let guarded = |name| {
            Expr::integer(0).with_domain_condition(DomainCondition::NonZero(Expr::symbol(name)))
        };
        let (a, b, x) = (guarded("a"), guarded("b"), guarded("x"));
        let c = gegenbauer_c(0, &a, &x).unwrap();
        let p = jacobi_p(0, &a, &b, &x).unwrap();
        assert_eq!(c.without_conditions(), Expr::integer(1));
        assert_eq!(p.without_conditions(), Expr::integer(1));
        assert_eq!(c.domain_conditions().len(), 2);
        assert_eq!(p.domain_conditions().len(), 3);
    }

    #[test]
    fn unaddressable_polynomial_buffers_fail_explicitly() {
        let requested = MAX_LEGENDRE_DEGREE + 1;
        let zero = Expr::integer(0);
        let expected = Err(OrthogonalPolynomialError::DegreeLimitExceeded {
            requested,
            maximum: MAX_LEGENDRE_DEGREE,
        });
        assert_eq!(gegenbauer_c(requested, &zero, &zero), expected);
        assert_eq!(jacobi_p(requested, &zero, &zero, &zero), expected);
        let variable = Symbol::new("x");
        assert_eq!(
            legendre_polynomial(requested, &variable),
            Err(OrthogonalPolynomialError::DegreeLimitExceeded {
                requested,
                maximum: MAX_LEGENDRE_DEGREE,
            })
        );
        assert_eq!(
            associated_laguerre_polynomial(MAX_LEGENDRE_DEGREE, &Expr::symbol("a"), &variable),
            Err(OrthogonalPolynomialError::Allocation)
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
        for degree in [BigInt::from(-1), BigInt::from(usize::MAX) + 1u8] {
            assert_eq!(
                legendre_p_value(&Expr::integer(degree.clone()), Expr::symbol("x")),
                Err(OrthogonalPolynomialError::InvalidDegreeIndex { degree })
            );
        }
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
