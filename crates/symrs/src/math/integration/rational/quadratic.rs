use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};

use crate::math::RationalFunctionError;
use crate::{Expr, Polynomial, RationalFunction, Symbol, UniPolynomial};

use super::{
    IntegrationError, IntegrationResource, RationalIntegrationLimits, check_coefficient,
    dense_from_polynomial, resource_limit,
};

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct QuadraticPower {
    pub(super) centered_variable: UniPolynomial,
    pub(super) quadratic: UniPolynomial,
    pub(super) radius_squared: BigRational,
    pub(super) radius: Option<BigRational>,
    pub(super) exponent: usize,
}

#[derive(Clone, Debug)]
pub(super) struct QuadraticPartialFraction {
    pub(super) evidence: QuadraticPower,
    pub(super) linear_coefficient: BigRational,
    pub(super) constant_coefficient: BigRational,
}

/// A conjugate pair of positive real quadratics represented over a quadratic
/// real extension. Its exact rational data certifies the product and the
/// constant-residue partial fraction without storing approximate roots.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct AlgebraicQuadraticPair {
    pub(super) denominator_scale: BigRational,
    pub(super) quadratic_constant: BigRational,
    pub(super) center_squared: BigRational,
    pub(super) radius_squared: BigRational,
    pub(super) partial_fraction_coefficient: BigRational,
}

impl AlgebraicQuadraticPair {
    pub(super) fn is_valid_shape(&self) -> bool {
        !self.denominator_scale.is_zero()
            && self.quadratic_constant.is_positive()
            && self.center_squared.is_positive()
            && self.radius_squared.is_positive()
            && &self.center_squared + &self.radius_squared == self.quadratic_constant
            && !self.partial_fraction_coefficient.is_zero()
    }

    fn monic_denominator(&self) -> UniPolynomial {
        let two = BigRational::from_integer(BigInt::from(2));
        let four = BigRational::from_integer(BigInt::from(4));
        let x_squared = &two * &self.quadratic_constant - &four * &self.center_squared;
        UniPolynomial::from_coefficients([
            &self.quadratic_constant * &self.quadratic_constant,
            BigRational::zero(),
            x_squared,
            BigRational::zero(),
            BigRational::one(),
        ])
    }

    pub(super) fn proves_denominator(
        &self,
        denominator: &Polynomial,
        variable: &Symbol,
    ) -> Result<bool, IntegrationError> {
        if !self.is_valid_shape() {
            return Ok(false);
        }
        matches_denominator(
            self.monic_denominator().scale(&self.denominator_scale),
            denominator,
            variable,
        )
    }

    pub(super) fn derivative(
        &self,
        variable: &Symbol,
    ) -> Result<RationalFunction, IntegrationError> {
        if !self.is_valid_shape() {
            return Err(IntegrationError::PartialFractionFailure);
        }
        let two = BigRational::from_integer(BigInt::from(2));
        let scale = &two * &self.partial_fraction_coefficient;
        let numerator = UniPolynomial::from_coefficients([
            &scale * &self.quadratic_constant,
            BigRational::zero(),
            scale,
        ]);
        Ok(numerator.to_rational_function(&self.monic_denominator(), variable)?)
    }

    pub(super) fn to_expr(&self, variable: &Symbol) -> Result<Expr, RationalFunctionError> {
        let inverse_radius =
            positive_rational_square_root_expr(&(BigRational::one() / &self.radius_squared))?;
        let center = positive_rational_square_root_expr(&self.center_squared)?;
        let variable = Expr::symbol(variable.name());
        let positive_center = Expr::add([variable.clone(), center.clone()]);
        let negative_center = Expr::add([variable, Expr::mul([Expr::integer(-1), center])]);
        let coefficient = Expr::from_normalized_rational(self.partial_fraction_coefficient.clone());
        let scale = Expr::mul([coefficient, inverse_radius.clone()]);
        Ok(Expr::add([
            Expr::mul([
                scale.clone(),
                Expr::arctan(Expr::mul([inverse_radius.clone(), positive_center])),
            ]),
            Expr::mul([
                scale,
                Expr::arctan(Expr::mul([inverse_radius, negative_center])),
            ]),
        ]))
    }
}

impl QuadraticPower {
    pub(super) fn is_valid_shape(&self) -> bool {
        if self.exponent == 0
            || !self.radius_squared.is_positive()
            || self.radius.as_ref().is_some_and(|radius| {
                !radius.is_positive() || radius * radius != self.radius_squared
            })
            || self.centered_variable.degree() != Some(1)
            || self.centered_variable.coefficient(1) != BigRational::one()
            || self.quadratic.degree() != Some(2)
            || self.quadratic.coefficient(2) != BigRational::one()
        {
            return false;
        }
        let square = self.centered_variable.mul(&self.centered_variable);
        square.add(&UniPolynomial::constant(self.radius_squared.clone())) == self.quadratic
    }

    pub(super) fn proves_denominator(
        &self,
        denominator: &Polynomial,
        variable: &Symbol,
    ) -> Result<bool, IntegrationError> {
        if !self.is_valid_shape() {
            return Ok(false);
        }
        matches_denominator(
            self.quadratic.try_pow(self.exponent)?,
            denominator,
            variable,
        )
    }
}

fn matches_denominator(
    expected: UniPolynomial,
    denominator: &Polynomial,
    variable: &Symbol,
) -> Result<bool, IntegrationError> {
    match dense_from_polynomial(denominator, variable, RationalIntegrationLimits::default()) {
        Ok(actual) => Ok(expected == actual),
        Err(IntegrationError::VariableMismatch { .. } | IntegrationError::NotUnivariate) => {
            Ok(false)
        }
        Err(error) => Err(error),
    }
}

pub(super) fn recognize_quadratic_power(
    denominator: &UniPolynomial,
    limits: RationalIntegrationLimits,
) -> Result<Option<QuadraticPower>, IntegrationError> {
    let Some(degree) = denominator.degree() else {
        return Ok(None);
    };
    if degree < 2 || degree % 2 != 0 {
        return Ok(None);
    }
    let exponent = degree / 2;
    let exponent_rational = BigRational::from_integer(BigInt::from(exponent));
    if denominator.leading_coefficient() != Some(&BigRational::one()) {
        return Ok(None);
    }

    // For Q(x)^n with Q=x^2+q1*x+q0, the top two
    // non-leading coefficients determine q1 and q0 exactly.
    let linear_coefficient = denominator.coefficient(degree - 1) / &exponent_rational;
    let choose_two = BigRational::from_integer(
        BigInt::from(exponent) * BigInt::from(exponent.saturating_sub(1)) / BigInt::from(2),
    );
    let constant_coefficient = (denominator.coefficient(degree - 2)
        - choose_two * &linear_coefficient * &linear_coefficient)
        / &exponent_rational;
    check_coefficient(&linear_coefficient, limits)?;
    check_coefficient(&constant_coefficient, limits)?;
    let quadratic = UniPolynomial::from_coefficients([
        constant_coefficient.clone(),
        linear_coefficient.clone(),
        BigRational::one(),
    ]);
    if quadratic.try_pow(exponent)? != *denominator {
        return Ok(None);
    }

    let half_linear = linear_coefficient / BigRational::from_integer(BigInt::from(2));
    let radius_squared = &constant_coefficient - &half_linear * &half_linear;
    if !radius_squared.is_positive() {
        return Ok(None);
    }
    let radius = rational_square_root(&radius_squared);
    if degree > limits.max_partial_fraction_dimension {
        return Err(resource_limit(
            IntegrationResource::PartialFractionDimension,
            limits.max_partial_fraction_dimension as u64,
        ));
    }
    let centered_variable = UniPolynomial::from_coefficients([half_linear, BigRational::one()]);
    for coefficient in quadratic
        .coefficients()
        .iter()
        .chain(centered_variable.coefficients().iter())
        .chain([&radius_squared])
    {
        check_coefficient(coefficient, limits)?;
    }
    let positive_evidence = QuadraticPower {
        centered_variable,
        quadratic,
        radius_squared,
        radius,
        exponent,
    };
    debug_assert!(positive_evidence.is_valid_shape());
    Ok(Some(positive_evidence))
}

pub(super) fn recognize_positive_even_quadratic_product(
    denominator: &UniPolynomial,
    limits: RationalIntegrationLimits,
) -> Result<Option<(QuadraticPower, QuadraticPower)>, IntegrationError> {
    if denominator.degree() != Some(4)
        || denominator.leading_coefficient() != Some(&BigRational::one())
        || !denominator.coefficient(3).is_zero()
        || !denominator.coefficient(1).is_zero()
    {
        return Ok(None);
    }
    let sum = denominator.coefficient(2);
    let product = denominator.coefficient(0);
    check_coefficient(&sum, limits)?;
    check_coefficient(&product, limits)?;
    let discriminant = &sum * &sum - BigRational::from_integer(BigInt::from(4)) * &product;
    check_coefficient(&discriminant, limits)?;
    let Some(discriminant_root) = rational_square_root(&discriminant) else {
        return Ok(None);
    };
    let two = BigRational::from_integer(BigInt::from(2));
    let first_constant = (&sum - &discriminant_root) / &two;
    let second_constant = (&sum + discriminant_root) / two;
    if !first_constant.is_positive()
        || !second_constant.is_positive()
        || first_constant == second_constant
    {
        return Ok(None);
    }
    check_coefficient(&first_constant, limits)?;
    check_coefficient(&second_constant, limits)?;
    let first_quadratic = UniPolynomial::from_coefficients([
        first_constant.clone(),
        BigRational::zero(),
        BigRational::one(),
    ]);
    let second_quadratic = UniPolynomial::from_coefficients([
        second_constant.clone(),
        BigRational::zero(),
        BigRational::one(),
    ]);
    if first_quadratic.try_mul(&second_quadratic)? != *denominator {
        return Ok(None);
    }
    Ok(Some((
        positive_centered_quadratic(first_quadratic, first_constant),
        positive_centered_quadratic(second_quadratic, second_constant),
    )))
}

pub(super) fn recognize_algebraic_quadratic_pair(
    proper_part: &UniPolynomial,
    denominator: &UniPolynomial,
    limits: RationalIntegrationLimits,
) -> Result<Option<AlgebraicQuadraticPair>, IntegrationError> {
    if denominator.degree() != Some(4)
        || !denominator.coefficient(1).is_zero()
        || !denominator.coefficient(3).is_zero()
    {
        return Ok(None);
    }
    let Some(denominator_scale) = denominator.leading_coefficient().cloned() else {
        return Ok(None);
    };
    let constant = denominator.coefficient(0) / &denominator_scale;
    let x_squared = denominator.coefficient(2) / &denominator_scale;
    check_coefficient(&denominator_scale, limits)?;
    check_coefficient(&constant, limits)?;
    check_coefficient(&x_squared, limits)?;
    let Some(quadratic_constant) = rational_square_root(&constant) else {
        return Ok(None);
    };
    check_coefficient(&quadratic_constant, limits)?;
    let two = BigRational::from_integer(BigInt::from(2));
    let four = BigRational::from_integer(BigInt::from(4));
    let center_coefficient_squared = &two * &quadratic_constant - x_squared;
    check_coefficient(&center_coefficient_squared, limits)?;
    if !center_coefficient_squared.is_positive() {
        return Ok(None);
    }
    let center_squared = &center_coefficient_squared / &four;
    let radius_squared = &quadratic_constant - &center_squared;
    check_coefficient(&center_squared, limits)?;
    check_coefficient(&radius_squared, limits)?;
    if !radius_squared.is_positive() {
        return Ok(None);
    }

    let numerator_scale = proper_part.coefficient(2);
    if numerator_scale.is_zero()
        || !proper_part.coefficient(1).is_zero()
        || proper_part.coefficient(0) != &numerator_scale * &quadratic_constant
        || proper_part.degree() != Some(2)
    {
        return Ok(None);
    }
    check_coefficient(&numerator_scale, limits)?;
    check_coefficient(&(&numerator_scale * &quadratic_constant), limits)?;
    const PARTIAL_FRACTION_DIMENSION: usize = 2;
    if PARTIAL_FRACTION_DIMENSION > limits.max_partial_fraction_dimension {
        return Err(resource_limit(
            IntegrationResource::PartialFractionDimension,
            limits.max_partial_fraction_dimension as u64,
        ));
    }

    let pair = AlgebraicQuadraticPair {
        denominator_scale: denominator_scale.clone(),
        quadratic_constant,
        center_squared,
        radius_squared,
        partial_fraction_coefficient: numerator_scale / (&two * &denominator_scale),
    };
    for coefficient in [
        &pair.denominator_scale,
        &pair.quadratic_constant,
        &pair.center_squared,
        &pair.radius_squared,
        &pair.partial_fraction_coefficient,
        &center_coefficient_squared,
    ] {
        check_coefficient(coefficient, limits)?;
    }
    check_coefficient(
        &(&two * &pair.partial_fraction_coefficient * &pair.quadratic_constant),
        limits,
    )?;
    limits.check_bits(pair.monic_denominator().coefficient_bits())?;
    if !pair.is_valid_shape() || pair.monic_denominator().scale(&denominator_scale) != *denominator
    {
        return Ok(None);
    }
    Ok(Some(pair))
}

fn positive_centered_quadratic(
    quadratic: UniPolynomial,
    radius_squared: BigRational,
) -> QuadraticPower {
    QuadraticPower {
        centered_variable: UniPolynomial::from_coefficients([
            BigRational::zero(),
            BigRational::one(),
        ]),
        quadratic,
        radius: rational_square_root(&radius_squared),
        radius_squared,
        exponent: 1,
    }
}

pub(super) fn solve_quadratic_partial_fractions(
    proper_part: &UniPolynomial,
    quadratic: &QuadraticPower,
    limits: RationalIntegrationLimits,
) -> Result<Vec<BigRational>, IntegrationError> {
    let dimension = quadratic
        .exponent
        .checked_mul(2)
        .ok_or_else(|| resource_limit(IntegrationResource::PartialFractionDimension, u64::MAX))?;
    if dimension > limits.max_partial_fraction_dimension {
        return Err(resource_limit(
            IntegrationResource::PartialFractionDimension,
            limits.max_partial_fraction_dimension as u64,
        ));
    }
    let center = quadratic.centered_variable.coefficient(0);
    let mut residual = proper_part.clone();
    let mut coefficients = vec![BigRational::zero(); dimension];
    for order in (1..=quadratic.exponent).rev() {
        let (quotient, remainder) = residual
            .try_div_rem(&quadratic.quadratic)?
            .ok_or(IntegrationError::PolynomialDivisionByZero)?;
        if remainder.degree().is_some_and(|degree| degree > 1) {
            return Err(IntegrationError::PartialFractionFailure);
        }
        let centered_coefficient = remainder.coefficient(1);
        let constant_coefficient = remainder.coefficient(0) - &centered_coefficient * &center;
        check_coefficient(&centered_coefficient, limits)?;
        check_coefficient(&constant_coefficient, limits)?;
        coefficients[2 * (order - 1)] = centered_coefficient;
        coefficients[2 * (order - 1) + 1] = constant_coefficient;
        residual = quotient;
        limits.check_bits(residual.coefficient_bits())?;
    }
    if !residual.is_zero() {
        return Err(IntegrationError::PartialFractionFailure);
    }
    Ok(coefficients)
}

pub(super) fn solve_two_quadratic_partial_fractions(
    proper_part: &UniPolynomial,
    first: &QuadraticPower,
    second: &QuadraticPower,
    limits: RationalIntegrationLimits,
) -> Result<[QuadraticPartialFraction; 2], IntegrationError> {
    if first.exponent != 1
        || second.exponent != 1
        || !first.is_valid_shape()
        || !second.is_valid_shape()
    {
        return Err(IntegrationError::PartialFractionFailure);
    }
    let first_constant = first.quadratic.coefficient(0);
    let second_constant = second.quadratic.coefficient(0);
    let determinant = &second_constant - &first_constant;
    if determinant.is_zero() || proper_part.degree().is_some_and(|degree| degree >= 4) {
        return Err(IntegrationError::PartialFractionFailure);
    }
    if 4 > limits.max_partial_fraction_dimension {
        return Err(resource_limit(
            IntegrationResource::PartialFractionDimension,
            limits.max_partial_fraction_dimension as u64,
        ));
    }

    // N=(A*x+B)*Q2+(C*x+D)*Q1. The four coefficient identities
    // uniquely determine A,B,C,D because the two quadratic constants differ.
    let n0 = proper_part.coefficient(0);
    let n1 = proper_part.coefficient(1);
    let n2 = proper_part.coefficient(2);
    let n3 = proper_part.coefficient(3);
    let first_linear = (n1 - &first_constant * &n3) / &determinant;
    let second_linear = n3 - &first_linear;
    let first_constant_coefficient = (n0 - &first_constant * &n2) / &determinant;
    let second_constant_coefficient = n2 - &first_constant_coefficient;

    for coefficient in [
        &first_linear,
        &second_linear,
        &first_constant_coefficient,
        &second_constant_coefficient,
    ] {
        check_coefficient(coefficient, limits)?;
    }
    let first_numerator = UniPolynomial::from_coefficients([
        first_constant_coefficient.clone(),
        first_linear.clone(),
    ]);
    let second_numerator = UniPolynomial::from_coefficients([
        second_constant_coefficient.clone(),
        second_linear.clone(),
    ]);
    let reconstructed = first_numerator
        .try_mul(&second.quadratic)?
        .add(&second_numerator.try_mul(&first.quadratic)?);
    if reconstructed != *proper_part {
        return Err(IntegrationError::PartialFractionFailure);
    }
    Ok([
        QuadraticPartialFraction {
            evidence: first.clone(),
            linear_coefficient: first_linear,
            constant_coefficient: first_constant_coefficient,
        },
        QuadraticPartialFraction {
            evidence: second.clone(),
            linear_coefficient: second_linear,
            constant_coefficient: second_constant_coefficient,
        },
    ])
}

fn rational_square_root(value: &BigRational) -> Option<BigRational> {
    if !value.is_positive() {
        return None;
    }
    let numerator = integer_square_root(value.numer())?;
    let denominator = integer_square_root(value.denom())?;
    Some(BigRational::new(numerator, denominator))
}

pub(super) fn quadratic_radius_expr(
    radius_squared: &BigRational,
) -> Result<Expr, RationalFunctionError> {
    if let Some(radius) = rational_square_root(radius_squared) {
        return Ok(Expr::from_normalized_rational(radius));
    }
    Ok(Expr::pow_rational(
        Expr::from_normalized_rational(radius_squared.clone()),
        BigRational::new(BigInt::one(), BigInt::from(2)),
    )?)
}

fn positive_rational_square_root_expr(value: &BigRational) -> Result<Expr, RationalFunctionError> {
    if let Some(root) = rational_square_root(value) {
        return Ok(Expr::from_normalized_rational(root));
    }
    let numerator = value.numer();
    let denominator = value.denom();
    let half = BigRational::new(BigInt::one(), BigInt::from(2));
    let numerator_root = integer_square_root(numerator);
    let denominator_root = integer_square_root(denominator);
    match (numerator_root, denominator_root) {
        (Some(root), _) => {
            let coefficient =
                BigRational::from_integer(root) / BigRational::from_integer(denominator.clone());
            let radical = Expr::pow_rational(
                Expr::from_normalized_rational(BigRational::from_integer(denominator.clone())),
                half,
            )?;
            Ok(Expr::mul([
                Expr::from_normalized_rational(coefficient),
                radical,
            ]))
        }
        (None, Some(root)) => {
            let radical = Expr::pow_rational(
                Expr::from_normalized_rational(BigRational::from_integer(numerator.clone())),
                half,
            )?;
            let coefficient = BigRational::one() / BigRational::from_integer(root);
            Ok(Expr::mul([
                Expr::from_normalized_rational(coefficient),
                radical,
            ]))
        }
        (None, None) => {
            let numerator_radical = Expr::pow_rational(
                Expr::from_normalized_rational(BigRational::from_integer(numerator.clone())),
                half.clone(),
            )?;
            let denominator_radical = Expr::pow_rational(
                Expr::from_normalized_rational(BigRational::from_integer(denominator.clone())),
                half,
            )?;
            let coefficient = BigRational::one() / BigRational::from_integer(denominator.clone());
            Ok(Expr::mul([
                Expr::from_normalized_rational(coefficient),
                numerator_radical,
                denominator_radical,
            ]))
        }
    }
}

pub(super) fn inverse_quadratic_radius_expr(
    radius_squared: &BigRational,
) -> Result<Expr, RationalFunctionError> {
    if let Some(radius) = rational_square_root(radius_squared) {
        return Ok(Expr::from_normalized_rational(BigRational::one() / radius));
    }
    Ok(Expr::pow_rational(
        Expr::from_normalized_rational(BigRational::one() / radius_squared),
        BigRational::new(BigInt::one(), BigInt::from(2)),
    )?)
}

fn integer_square_root(value: &BigInt) -> Option<BigInt> {
    if value.is_negative() {
        return None;
    }
    if value.is_zero() {
        return Some(BigInt::zero());
    }
    let shift = usize::try_from(value.bits().div_ceil(2)).ok()?;
    let mut estimate = BigInt::one() << shift;
    loop {
        let next = (&estimate + value / &estimate) >> 1usize;
        if next >= estimate {
            return (&estimate * &estimate == *value).then_some(estimate);
        }
        estimate = next;
    }
}
