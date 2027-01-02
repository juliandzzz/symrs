//! Rational kernels and differential operators for hyperlogarithms.

use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs_algebra::factorization::multivariate_factorization::{
    MultivariateFactorizationError, MultivariateFactorizationOutcome,
    factor_multivariate_polynomial,
};
use symrs_algebra::{
    CompactPoly, ParametricPolynomial, ParametricPolynomialError, Polynomial, RationalFunction,
    RationalFunctionError, UniPolynomial,
};
use symrs_core::{ExactConstant, Expr, Symbol};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum RationalKernelError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error(transparent)]
    Rational(#[from] RationalFunctionError),
    #[error(transparent)]
    Polynomial(#[from] ParametricPolynomialError),
    #[error(transparent)]
    Factorization(#[from] MultivariateFactorizationError),
    #[error("{0} is not linear in the integration variable")]
    Nonlinear(Expr),
    #[error("linear factorization exceeded its resource limits: {0:?}")]
    FactorizationLimit(symrs_algebra::factorization::multivariate_factorization::MultivariateFactorizationResourceLimit),
    #[error("degree in {0:?} cannot be represented by signed primitive powers")]
    DegreeLimit(Symbol),
    #[error("endpoint expansion exceeds allocation capacity")]
    EndpointCapacity,
}

pub(super) enum Kernel {
    Power(i32),
    Pole { root: RationalFunction, order: u32 },
}

impl Kernel {
    pub(super) fn pole(root: RationalFunction, order: u32) -> Self {
        if root.is_zero() {
            Self::Power(-i32::try_from(order).expect("bounded pole order"))
        } else {
            Self::Pole { root, order }
        }
    }

    pub(super) fn to_rational(
        &self,
        variable: &Symbol,
    ) -> Result<RationalFunction, RationalFunctionError> {
        let x = RationalFunction::variable(variable.clone());
        match self {
            Self::Power(power) if *power >= 0 => x.pow(power.unsigned_abs()),
            Self::Power(power) => x.reciprocal()?.pow(power.unsigned_abs()),
            Self::Pole { root, order } => x.sub(root)?.reciprocal()?.pow(*order),
        }
    }
}

/// Integrates the reciprocal of a pole-free, nondegenerate quadratic on `[0, ∞)`.
pub(super) fn integrate_positive_quadratic_reciprocal(
    denominator: &Polynomial,
    variable: &Symbol,
) -> Option<Expr> {
    let polynomial = UniPolynomial::from_polynomial(denominator, variable, 2).ok()?;
    let [c, b, a] = polynomial.coefficients() else {
        return None;
    };
    let four_ac = a * c * BigRational::from_integer(4.into());
    let discriminant = b * b - &four_ac;
    if !a.is_positive()
        || !c.is_positive()
        || discriminant.is_zero()
        || (discriminant.is_positive() && !b.is_positive())
    {
        return None;
    }
    // The test above proves strict positivity at and beyond zero. Since the
    // integrand decays as x⁻², completing the square gives an absolutely convergent period.
    let magnitude = discriminant.abs();
    let radical = Expr::pow_rational(
        Expr::from(magnitude.clone()),
        BigRational::new(1.into(), 2.into()),
    )
    .expect("square root of a strictly positive rational");
    let inverse_radical = Expr::mul([Expr::from(magnitude.recip()), radical.clone()]);
    let phase = if discriminant.is_positive() {
        // (b + sqrt(Δ))/(b - sqrt(Δ)) = (b + sqrt(Δ))²/(4ac), with b > sqrt(Δ).
        let sum = Expr::add([Expr::from(b.clone()), radical]);
        let ratio = Expr::mul([
            Expr::from(four_ac.recip()),
            Expr::pow(sum, 2).expect("square"),
        ]);
        Expr::apply("Log", [ratio])
    } else {
        let arg = Expr::mul([Expr::from(b.clone()), inverse_radical.clone()]);
        Expr::add([
            Expr::exact_constant(ExactConstant::Pi),
            Expr::mul([Expr::integer(-2), Expr::arctan(arg)]),
        ])
    };
    Some(Expr::mul([phase, inverse_radical]))
}

pub(super) fn decompose(
    rational: &RationalFunction,
    variable: &Symbol,
    alphabet: &[Polynomial],
) -> Result<Vec<(Kernel, RationalFunction)>, RationalKernelError> {
    symrs_core::check_cancelled()?;
    let n = variable_degree(rational.numerator(), variable);
    let d = variable_degree(rational.denominator(), variable);
    // A polynomial primitive raises the degree by one; either endpoint can negate it.
    if n.saturating_sub(d) >= i32::MAX as u32 || d > i32::MAX as u32 {
        return Err(RationalKernelError::DegreeLimit(variable.clone()));
    }
    if rational.numerator().term_count() == 1 && rational.denominator().term_count() == 1 {
        let power = (i64::from(n) - i64::from(d)) as i32;
        let coefficient = rational.substitute(&std::collections::HashMap::from([(
            variable.clone(),
            RationalFunction::one(),
        )]))?;
        return Ok(vec![(Kernel::Power(power), coefficient)]);
    }
    let numerator = ParametricPolynomial::from_expr(&rational.numerator().to_expr(), variable)?;
    let denominator = ParametricPolynomial::from_expr(&rational.denominator().to_expr(), variable)?;
    let (polynomial, proper) = numerator.div_rem(&denominator)?;
    let mut result = Vec::new();
    for power in 0..=polynomial.degree().unwrap_or(0) {
        symrs_core::check_cancelled()?;
        let coefficient = polynomial.coefficient(power);
        if !coefficient.is_zero() {
            result.push((Kernel::Power(power as i32), coefficient));
        }
    }
    for (root, order) in roots(rational.denominator(), variable, alphabet)? {
        symrs_core::check_cancelled()?;
        let cofactor = if denominator.degree() == Some(order as usize) {
            // All roots are this one: the remaining factor is the leading coefficient.
            ParametricPolynomial::constant(
                variable.clone(),
                denominator.coefficient(order as usize),
            )
        } else {
            let linear = ParametricPolynomial::indeterminate(variable.clone()).sub(
                &ParametricPolynomial::constant(variable.clone(), root.clone()),
            )?;
            let mut cofactor = denominator.clone();
            for _ in 0..order {
                symrs_core::check_cancelled()?;
                cofactor = cofactor.exact_quotient(&linear)?;
            }
            cofactor
        };
        let jets = divide_jets(&proper, &cofactor, &root, order as usize)?;
        for (index, coefficient) in jets.into_iter().enumerate() {
            if !coefficient.is_zero() {
                result.push((
                    Kernel::pole(root.clone(), order - index as u32),
                    coefficient,
                ));
            }
        }
    }
    Ok(result)
}

/// The logarithm of a positive rational argument can be rebased at zero by
/// separating its leading monomial and its normalized linear factors.
pub(super) fn log_factors(
    rational: &RationalFunction,
    variable: &Symbol,
    alphabet: &[Polynomial],
) -> Result<(RationalFunction, Vec<(RationalFunction, i64)>), RationalKernelError> {
    let numerator = rational.numerator();
    let denominator = rational.denominator();
    let leading = leading_at_zero(rational, variable)?
        .expect("a logarithmic differential requires a nonzero argument")
        .coefficient;
    let mut divisors = Vec::new();
    divisors.extend(
        roots(numerator, variable, alphabet)?
            .into_iter()
            .map(|(root, m)| (root, i64::from(m))),
    );
    divisors.extend(
        roots(denominator, variable, alphabet)?
            .into_iter()
            .map(|(root, m)| (root, -i64::from(m))),
    );
    Ok((leading, divisors))
}

pub(super) struct LeadingMonomial {
    pub(super) order: i64,
    pub(super) coefficient: RationalFunction,
}

/// The lowest nonzero Laurent monomial at zero; `None` denotes identically zero.
pub(super) fn leading_at_zero(
    rational: &RationalFunction,
    variable: &Symbol,
) -> Result<Option<LeadingMonomial>, RationalKernelError> {
    if rational.is_zero() {
        return Ok(None);
    }
    let (n, numerator) = edge_coefficient(rational.numerator(), variable)?;
    let (d, denominator) = edge_coefficient(rational.denominator(), variable)?;
    Ok(Some(LeadingMonomial {
        order: n as i64 - d as i64,
        coefficient: numerator.div(&denominator)?,
    }))
}

pub(super) fn dlog_edges(
    letters: &[RationalFunction],
    endpoint: &RationalFunction,
) -> Result<Vec<(usize, RationalFunction)>, RationalFunctionError> {
    assert_ne!(
        letters.first(),
        Some(endpoint),
        "endpoint regularity is checked by the caller"
    );
    let zero = RationalFunction::zero();
    let mut edges = Vec::new();
    let mut start = 0;
    while let Some(letter) = letters.get(start) {
        // Deleting anywhere in a repeated run gives the same word. Sum its
        // dlogs first, so that the coincident internal edges cancel.
        let end = start + letters[start..].iter().take_while(|a| *a == letter).count();
        let before = if start == 0 {
            endpoint
        } else {
            &letters[start - 1]
        };
        let after = letters.get(end).unwrap_or(&zero);
        let numerator = before.sub(letter)?;
        let denominator = after.sub(letter)?;
        // The only remaining zero edge is at the basepoint. Its fixed unit
        // tangent contributes no dlog.
        let ratio = if denominator.is_zero() {
            numerator
        } else {
            numerator.div(&denominator)?
        };
        edges.push((start, ratio));
        start = end;
    }
    Ok(edges)
}

pub(super) fn logarithmic_differential(
    ratio: &RationalFunction,
    variable: &Symbol,
) -> Result<RationalFunction, RationalFunctionError> {
    polynomial_dlog(ratio.numerator(), variable)?
        .sub(&polynomial_dlog(ratio.denominator(), variable)?)
}

pub(super) fn polynomial_dlog(
    polynomial: &Polynomial,
    variable: &Symbol,
) -> Result<RationalFunction, RationalFunctionError> {
    RationalFunction::new(polynomial.partial_derivative(variable), polynomial.clone())
}

fn roots(
    polynomial: &Polynomial,
    variable: &Symbol,
    alphabet: &[Polynomial],
) -> Result<Vec<(RationalFunction, u32)>, RationalKernelError> {
    symrs_core::check_cancelled()?;
    let degree = variable_degree(polynomial, variable);
    if degree > 0 && polynomial.term_count() == 1 {
        return Ok(vec![(RationalFunction::zero(), degree)]);
    }
    let mut result = Vec::new();
    if degree > 1 && !alphabet.is_empty() {
        let mut quotient = CompactPoly::from_polynomial(polynomial).0;
        let mut remaining_degree = degree;
        for factor in alphabet
            .iter()
            .filter(|factor| variable_degree(factor, variable) == 1)
        {
            // Gauss’s lemma lifts division by the Q-associate of a primitive
            // hinted factor to exact division of the cleared integer dividend.
            let divisor = CompactPoly::from_polynomial(factor).0.primitive_part();
            let mut order = 0;
            while remaining_degree > 0 {
                symrs_core::check_cancelled()?;
                let Some(next) = quotient
                    .div_exact(&divisor)
                    .map_err(RationalFunctionError::from)?
                else {
                    break;
                };
                quotient = next;
                order += 1;
                remaining_degree -= 1;
            }
            if order != 0 {
                record_root(&mut result, linear_root(factor, variable)?, order);
            }
            if remaining_degree == 0 {
                return Ok(result);
            }
        }
        if remaining_degree < degree {
            factor_remaining(&quotient.to_polynomial(), variable, &mut result)?;
            return Ok(result);
        }
    }
    factor_remaining(polynomial, variable, &mut result)?;
    Ok(result)
}

fn factor_remaining(
    polynomial: &Polynomial,
    variable: &Symbol,
    result: &mut Vec<(RationalFunction, u32)>,
) -> Result<(), RationalKernelError> {
    match variable_degree(polynomial, variable) {
        0 => return Ok(()),
        1 => {
            record_root(result, linear_root(polynomial, variable)?, 1);
            return Ok(());
        }
        _ => (),
    }
    let parametric = ParametricPolynomial::from_expr(&polynomial.to_expr(), variable)?;
    for component in parametric.square_free_factorization()?.factors {
        symrs_core::check_cancelled()?;
        if component.factor.degree() == Some(1) {
            record_root(
                result,
                component.factor.coefficient(0).neg(),
                component.multiplicity,
            );
        } else {
            let cleared = RationalFunction::from_expr_algebraic(&component.factor.to_expr()?)?;
            factor_linear_component(
                cleared.numerator(),
                variable,
                component.multiplicity,
                result,
            )?;
        }
    }
    Ok(())
}

fn factor_linear_component(
    polynomial: &Polynomial,
    variable: &Symbol,
    multiplicity: u32,
    result: &mut Vec<(RationalFunction, u32)>,
) -> Result<(), RationalKernelError> {
    let factors = match factor_multivariate_polynomial(polynomial)? {
        MultivariateFactorizationOutcome::Complete(factors) => factors,
        MultivariateFactorizationOutcome::ResourceExhausted(limit) => {
            return Err(RationalKernelError::FactorizationLimit(limit));
        }
        MultivariateFactorizationOutcome::Zero => unreachable!("positive degree"),
    };
    for factor in factors.factors() {
        symrs_core::check_cancelled()?;
        let polynomial = factor.polynomial();
        match variable_degree(polynomial, variable) {
            0 => (),
            1 => {
                assert_eq!(factor.multiplicity(), 1, "square-free component");
                record_root(result, linear_root(polynomial, variable)?, multiplicity);
            }
            _ => return Err(RationalKernelError::Nonlinear(polynomial.to_expr())),
        }
    }
    Ok(())
}

fn record_root(result: &mut Vec<(RationalFunction, u32)>, root: RationalFunction, order: u32) {
    if let Some((_, total)) = result.iter_mut().find(|(seen, _)| *seen == root) {
        *total += order;
    } else {
        result.push((root, order));
    }
}

fn variable_degree(polynomial: &Polynomial, variable: &Symbol) -> u32 {
    polynomial
        .variables()
        .iter()
        .position(|v| v == variable)
        .map_or(0, |index| {
            polynomial
                .terms()
                .map(|(powers, _)| powers[index])
                .max()
                .unwrap_or(0)
        })
}

fn linear_root(
    polynomial: &Polynomial,
    variable: &Symbol,
) -> Result<RationalFunction, RationalKernelError> {
    let linear = ParametricPolynomial::from_expr(&polynomial.to_expr(), variable)?;
    Ok(linear.coefficient(0).neg().div(&linear.coefficient(1))?)
}

fn divide_jets(
    numerator: &ParametricPolynomial,
    denominator: &ParametricPolynomial,
    root: &RationalFunction,
    count: usize,
) -> Result<Vec<RationalFunction>, RationalKernelError> {
    if !crate::fits_dense_buffer::<RationalFunction>(&[count]) {
        return Err(RationalKernelError::EndpointCapacity);
    }
    let n = shifted_jet(numerator, root, count)?;
    let d = shifted_jet(denominator, root, count)?;
    let mut output: Vec<RationalFunction> = Vec::with_capacity(count);
    for (index, mut coefficient) in n.into_iter().enumerate() {
        for offset in 1..=index {
            symrs_core::check_cancelled()?;
            coefficient = coefficient.sub(&d[offset].mul(&output[index - offset])?)?;
        }
        output.push(coefficient.div(&d[0])?);
    }
    Ok(output)
}

fn shifted_jet(
    polynomial: &ParametricPolynomial,
    root: &RationalFunction,
    count: usize,
) -> Result<Vec<RationalFunction>, RationalKernelError> {
    let mut coefficients = vec![RationalFunction::zero(); count];
    for power in (0..=polynomial.degree().unwrap_or(0)).rev() {
        symrs_core::check_cancelled()?;
        for index in (1..count).rev() {
            symrs_core::check_cancelled()?;
            coefficients[index] = coefficients[index]
                .mul(root)?
                .add(&coefficients[index - 1])?;
        }
        coefficients[0] = coefficients[0]
            .mul(root)?
            .add(&polynomial.coefficient(power))?;
    }
    Ok(coefficients)
}

fn edge_coefficient(
    polynomial: &Polynomial,
    variable: &Symbol,
) -> Result<(usize, RationalFunction), ParametricPolynomialError> {
    let polynomial = ParametricPolynomial::from_expr(&polynomial.to_expr(), variable)?;
    Ok((0..=polynomial.degree().expect("nonzero polynomial"))
        .map(|index| (index, polynomial.coefficient(index)))
        .find(|(_, coefficient)| !coefficient.is_zero())
        .expect("nonzero polynomial has a first term"))
}

pub(super) fn integer(value: i64) -> RationalFunction {
    RationalFunction::from_rational(BigRational::from_integer(value.into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn laurent_kernels_exceed_the_dense_partial_fraction_bound() {
        let x = Symbol::new("x");
        let monomial = RationalFunction::variable(x.clone()).pow(257).unwrap();
        for (rational, expected) in [
            (monomial.clone(), 257),
            (monomial.reciprocal().unwrap(), -257),
        ] {
            let pieces = decompose(&rational, &x, &[]).unwrap();
            assert!(
                matches!(pieces.as_slice(), [(Kernel::Power(power), c)] if *power == expected && c.is_one())
            );
        }
        let overflow = RationalFunction::variable(x.clone())
            .pow(i32::MAX as u32)
            .unwrap();
        assert!(matches!(
            decompose(&overflow, &x, &[]),
            Err(RationalKernelError::DegreeLimit(_))
        ));
    }

    #[test]
    fn sparse_hints_strip_only_exact_divisors_and_factor_the_residual() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let z = Expr::symbol("z");
        let variable = x.as_symbol().unwrap();
        let repeated = Expr::add([Expr::mul([x.clone(), y.clone()]), Expr::integer(2)]);
        let missed = Expr::add([x.clone(), z.clone()]);
        let residual = Expr::add([y.clone(), z]);
        let polynomial = Polynomial::from_expr(&Expr::mul([
            Expr::pow(repeated.clone(), 3).unwrap(),
            missed,
            residual,
        ]))
        .unwrap();
        let hints = [
            Polynomial::from_expr(&Expr::add([x.clone(), Expr::integer(17)])).unwrap(),
            Polynomial::from_expr(&Expr::mul([Expr::rational(1, 2).unwrap(), repeated])).unwrap(),
        ];
        let factors = roots(&polynomial, variable, &hints).unwrap();
        assert_eq!(
            factors,
            [
                (
                    integer(-2)
                        .div(&RationalFunction::variable(y.as_symbol().unwrap().clone()))
                        .unwrap(),
                    3
                ),
                (RationalFunction::variable(Symbol::new("z")).neg(), 1),
            ]
        );
    }

    #[test]
    fn valid_hint_does_not_hide_a_nonlinear_residual() {
        let x = Expr::symbol("x");
        let variable = x.as_symbol().unwrap();
        let hinted = Expr::add([x.clone(), Expr::integer(1)]);
        let nonlinear = Expr::add([Expr::pow(x.clone(), 2).unwrap(), Expr::integer(1)]);
        let polynomial = Polynomial::from_expr(&Expr::mul([hinted.clone(), nonlinear])).unwrap();
        let hints = [Polynomial::from_expr(&hinted).unwrap()];
        assert!(matches!(
            roots(&polynomial, variable, &hints),
            Err(RationalKernelError::Nonlinear(_))
        ));
    }

    #[test]
    fn repeated_root_jets_reconstruct_improper_rational_function() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let variable = x.as_symbol().unwrap();
        let factor = Expr::add([Expr::mul([x.clone(), y.clone()]), Expr::integer(2)]);
        let hints = [Polynomial::from_expr(&factor).unwrap()];
        let rational = RationalFunction::from_expr_algebraic(&Expr::mul([
            Expr::add([Expr::pow(x.clone(), 4).unwrap(), y]),
            Expr::pow(factor, -3).unwrap(),
        ]))
        .unwrap();
        let pieces = decompose(&rational, variable, &hints).unwrap();
        assert_eq!(pieces.len(), 5);
        let reconstructed = pieces
            .into_iter()
            .try_fold(RationalFunction::zero(), |sum, (kernel, coefficient)| {
                sum.add(&coefficient.mul(&kernel.to_rational(variable)?)?)
            })
            .unwrap();
        assert_eq!(reconstructed, rational);
    }

    #[test]
    fn logarithmic_divisors_preserve_signed_multiplicities_and_leading_scale() {
        let x = Expr::symbol("x");
        let variable = x.as_symbol().unwrap();
        let numerator = Expr::add([Expr::mul([Expr::integer(2), x.clone()]), Expr::integer(3)]);
        let denominator = Expr::add([x.clone(), Expr::integer(1)]);
        let hints = [
            Polynomial::from_expr(&numerator).unwrap(),
            Polynomial::from_expr(&denominator).unwrap(),
        ];
        let rational = RationalFunction::from_expr_algebraic(&Expr::mul([
            Expr::pow(numerator, 3).unwrap(),
            Expr::pow(denominator, -2).unwrap(),
        ]))
        .unwrap();
        let (leading, divisors) = log_factors(&rational, variable, &hints).unwrap();
        assert_eq!(leading, integer(27));
        assert_eq!(
            divisors,
            [
                (integer(-3).div(&integer(2)).unwrap(), 3),
                (integer(-1), -2)
            ]
        );
    }
}
