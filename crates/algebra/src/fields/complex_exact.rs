//! Exact arithmetic in the Gaussian-rational field \(\mathbb{Q}(i)\).
//!
//! This module deliberately stops at algebraic operations and elementary
//! semantic facts. It does not define complex logarithms, roots, or noninteger
//! powers, whose principal branches require additional proof obligations.

use std::collections::HashMap;
use std::ops::{Add, Mul, Neg, Sub};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_core::{Cancelled, DomainCondition, ExactConstant, Expr, ExprView, check_cancelled};
use thiserror::Error;

/// An exact Gaussian rational `a + b*i`, with `a,b` in `Q` and `i^2 = -1`.
///
/// Each component is stored as a reduced BigRational. The representation is
/// therefore canonical componentwise, and operations are exact.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct GaussianRational {
    real: BigRational,
    imaginary: BigRational,
}

/// Errors from exact Gaussian-rational operations.
#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
pub enum GaussianRationalError {
    /// A rational component was constructed with a zero denominator.
    #[error("Gaussian-rational components must have nonzero denominators")]
    InvalidRationalComponent,
    /// Division by the zero Gaussian rational is undefined.
    #[error("division by zero in the Gaussian rationals")]
    DivisionByZero,
    /// The expression or one of its guards is outside the exact field.
    #[error("expression is not an unconditional Gaussian rational")]
    UnsupportedExpression,
    /// An exact value exceeded the caller’s bit budget.
    #[error("Gaussian-rational value exceeds {limit} bits")]
    BitBudgetExceeded {
        /// Maximum permitted bit length under the selected accounting rule.
        limit: u64,
    },
    /// The active cancellation scope was interrupted or timed out.
    #[error(transparent)]
    Cancelled(#[from] Cancelled),
}

impl GaussianRational {
    /// Constructs `real + imaginary*i` from exact rational components.
    ///
    /// Components are reduced again, so even unreduced BigRational::new_raw
    /// inputs are stored canonically. A raw component with zero denominator is
    /// rejected.
    ///
    /// # Errors
    /// Returns InvalidRationalComponent if either component has a zero denominator.
    pub fn new(real: BigRational, imaginary: BigRational) -> Result<Self, GaussianRationalError> {
        Ok(Self::from_normalized_parts(
            normalize_component(real)?,
            normalize_component(imaginary)?,
        ))
    }

    fn from_normalized_parts(real: BigRational, imaginary: BigRational) -> Self {
        Self { real, imaginary }
    }

    /// Returns the exact zero value.
    pub fn zero() -> Self {
        Self::from_normalized_parts(BigRational::zero(), BigRational::zero())
    }

    /// Returns the exact multiplicative identity.
    pub fn one() -> Self {
        Self::from_integer(1)
    }

    /// Returns the imaginary unit satisfying `i^2 = -1`.
    pub fn imaginary_unit() -> Self {
        Self::from_normalized_parts(BigRational::zero(), BigRational::one())
    }

    /// Embeds an arbitrary-precision integer in the real subfield `Q`.
    pub fn from_integer(value: impl Into<BigInt>) -> Self {
        Self::from_normalized_parts(BigRational::from_integer(value.into()), BigRational::zero())
    }

    /// Embeds a rational number in the real subfield `Q`.
    ///
    /// # Errors
    /// Returns InvalidRationalComponent if the input has a zero denominator.
    pub fn from_rational(value: BigRational) -> Result<Self, GaussianRationalError> {
        Self::new(value, BigRational::zero())
    }

    /// Evaluates a constant expression over `Q(i)` without a size limit.
    ///
    /// Accepts rationals, the nullary constant `I`, sums, products and signed
    /// integer powers. Nonzero guards must themselves be provable in `Q(i)`.
    ///
    /// # Errors
    /// Rejects unsupported nodes or guards, invalid rationals, division by
    /// zero and cancellation.
    pub fn from_expr(expression: &Expr) -> Result<Self, GaussianRationalError> {
        Self::from_expr_with_bit_budget(expression, None)
    }

    /// Like [`Self::from_expr`], checking each leaf and intermediate result
    /// against the optional per-component budget in [`Self::check_bits`].
    ///
    /// # Errors
    /// In addition to [`Self::from_expr`] errors, returns
    /// [`GaussianRationalError::BitBudgetExceeded`] when a value is too large.
    pub fn from_expr_with_bit_budget(
        expression: &Expr,
        max_bits: Option<u64>,
    ) -> Result<Self, GaussianRationalError> {
        evaluate_expression(expression, BitBudget::Component(max_bits))
    }

    /// Evaluates in Q(i), bounding the sum of the four numerator and denominator
    /// bit lengths at every leaf and intermediate result, including powers.
    ///
    /// # Errors
    /// Returns the same errors as [`Self::from_expr_with_bit_budget`], using
    /// the aggregate rather than the per-component limit.
    pub fn from_expr_with_total_bit_budget(
        expression: &Expr,
        max_bits: u64,
    ) -> Result<Self, GaussianRationalError> {
        evaluate_expression(expression, BitBudget::Total(max_bits))
    }

    /// Returns the canonical expression `a + b*I`.
    #[must_use]
    pub fn to_expr(&self) -> Expr {
        let real = Expr::from_normalized_rational(self.real.clone());
        if self.is_real() {
            return real;
        }
        let imaginary = Expr::mul([
            Expr::from_normalized_rational(self.imaginary.clone()),
            Expr::exact_constant(ExactConstant::ImaginaryUnit),
        ]);
        Expr::add([real, imaginary])
    }

    /// Returns the real component.
    pub const fn real_part(&self) -> &BigRational {
        &self.real
    }

    /// Returns the imaginary component.
    pub const fn imaginary_part(&self) -> &BigRational {
        &self.imaginary
    }

    /// Returns the rational value when this Gaussian rational is real.
    pub fn as_rational(&self) -> Option<&BigRational> {
        self.imaginary.is_zero().then_some(&self.real)
    }

    /// Returns whether this value is exactly zero.
    pub fn is_zero(&self) -> bool {
        self.real.is_zero() && self.imaginary.is_zero()
    }

    /// Returns whether this value belongs to the embedded real subfield `Q`.
    pub fn is_real(&self) -> bool {
        self.imaginary.is_zero()
    }

    /// Returns the field norm `a^2 + b^2` in `Q`.
    pub fn norm_squared(&self) -> BigRational {
        &self.real * &self.real + &self.imaginary * &self.imaginary
    }

    /// Returns the squared modulus, equivalently the field norm.
    #[must_use]
    pub fn norm_sq(&self) -> BigRational {
        self.norm_squared()
    }

    /// Returns the complex conjugate `a - b*i`.
    pub fn conjugate(&self) -> Self {
        Self::from_normalized_parts(self.real.clone(), -self.imaginary.clone())
    }

    /// Divides by a nonzero Gaussian rational exactly.
    ///
    /// # Errors
    /// Returns GaussianRationalError::DivisionByZero when denominator is
    /// exactly zero. No approximate or branch-sensitive operation is involved.
    pub fn try_div(&self, denominator: &Self) -> Result<Self, GaussianRationalError> {
        if denominator.is_zero() {
            return Err(GaussianRationalError::DivisionByZero);
        }
        let numerator = self * &denominator.conjugate();
        let norm = denominator.norm_squared();
        Ok(Self::from_normalized_parts(
            numerator.real / norm.clone(),
            numerator.imaginary / norm,
        ))
    }

    /// Checks the bit length of each reduced numerator and denominator.
    ///
    /// # Errors
    /// Returns [`GaussianRationalError::BitBudgetExceeded`] if any magnitude
    /// needs more than `limit` bits. Even zero has a one-bit denominator.
    pub fn check_bits(&self, limit: u64) -> Result<(), GaussianRationalError> {
        for part in [&self.real, &self.imaginary] {
            if part.numer().bits() > limit || part.denom().bits() > limit {
                return Err(GaussianRationalError::BitBudgetExceeded { limit });
            }
        }
        Ok(())
    }

    /// Raises this value to a signed integer power without a size limit.
    ///
    /// # Errors
    /// Returns an error on cancellation or a negative power of zero.
    pub fn pow_i64(&self, exponent: i64) -> Result<Self, GaussianRationalError> {
        self.checked_pow(&BigInt::from(exponent), None)
    }

    /// Exponentiation by squaring, with zero exponent denoting the empty product.
    /// `max_bits` bounds the base, its reciprocal if needed, and every reduced
    /// product as in [`Self::check_bits`]. It does not bound the exponent.
    ///
    /// # Errors
    /// Returns an error on cancellation, a negative power of zero, or a
    /// component exceeding the supplied bit budget.
    pub fn checked_pow(
        &self,
        exponent: &BigInt,
        max_bits: Option<u64>,
    ) -> Result<Self, GaussianRationalError> {
        self.pow_with_budget(exponent, BitBudget::Component(max_bits))
    }

    fn pow_with_budget(
        &self,
        exponent: &BigInt,
        budget: BitBudget,
    ) -> Result<Self, GaussianRationalError> {
        check_cancelled()?;
        if exponent.is_zero() {
            return Self::one().bounded(budget);
        }
        budget.check(self)?;
        let inverse;
        let base = if exponent.is_negative() {
            inverse = Self::one().try_div(self)?.bounded(budget)?;
            &inverse
        } else {
            self
        };
        let magnitude = exponent.magnitude();
        if base.is_zero() {
            return Ok(Self::zero());
        }
        // The four roots of unity only need the exponent modulo four.
        let is_sign = |q: &BigRational| q.denom().is_one() && q.numer().magnitude().is_one();
        if (base.is_real() && is_sign(&base.real))
            || (base.real.is_zero() && is_sign(&base.imaginary))
        {
            let odd_part = if magnitude.bit(0) {
                base.clone()
            } else {
                Self::one()
            };
            return Ok(if !base.is_real() && magnitude.bit(1) {
                -odd_part
            } else {
                odd_part
            });
        }
        let mut result = base.clone();
        for bit in (0..magnitude.bits() - 1).rev() {
            check_cancelled()?;
            result = (&result * &result).bounded(budget)?;
            if magnitude.bit(bit) {
                result = (&result * base).bounded(budget)?;
            }
        }
        Ok(result)
    }

    fn bounded(self, budget: BitBudget) -> Result<Self, GaussianRationalError> {
        budget.check(&self)?;
        Ok(self)
    }
}

#[derive(Clone, Copy)]
enum BitBudget {
    Component(Option<u64>),
    Total(u64),
}

impl BitBudget {
    fn check(self, value: &GaussianRational) -> Result<(), GaussianRationalError> {
        match self {
            Self::Component(None) => Ok(()),
            Self::Component(Some(limit)) => value.check_bits(limit),
            Self::Total(limit) => {
                let mut remaining = limit;
                for part in [value.real_part(), value.imaginary_part()] {
                    remaining = remaining
                        .checked_sub(part.numer().bits())
                        .and_then(|bits| bits.checked_sub(part.denom().bits()))
                        .ok_or(GaussianRationalError::BitBudgetExceeded { limit })?;
                }
                Ok(())
            }
        }
    }
}

/// Evaluates a dense polynomial over `Q` at `point` using Horner’s rule.
/// Coefficients start at the constant term; the empty slice represents zero.
///
/// # Errors
/// Returns an error on cancellation or a coefficient with zero denominator.
pub fn evaluate_exact_polynomial(
    coefficients: &[BigRational],
    point: &GaussianRational,
) -> Result<GaussianRational, GaussianRationalError> {
    check_cancelled()?;
    let Some((leading, rest)) = coefficients.split_last() else {
        return Ok(GaussianRational::zero());
    };
    let mut value = GaussianRational::from_rational(leading.clone())?;
    for coefficient in rest.iter().rev() {
        check_cancelled()?;
        let constant = normalize_component(coefficient.clone())?;
        value = &value * point;
        value.real += constant;
    }
    Ok(value)
}

// Evaluate guards and operands in postorder without recursing down deep DAGs.
fn evaluate_expression(
    expression: &Expr,
    budget: BitBudget,
) -> Result<GaussianRational, GaussianRationalError> {
    enum Step<'a> {
        Visit(&'a Expr),
        Finish(&'a Expr),
        RequireNonzero,
    }

    let mut shared = HashMap::<usize, GaussianRational>::new();
    let mut values = Vec::<GaussianRational>::new();
    let mut pending = vec![Step::Visit(expression)];
    while let Some(step) = pending.pop() {
        check_cancelled()?;
        match step {
            Step::Visit(expr) => {
                if let Some(value) = shared.get(&expr.value_node_id()) {
                    values.push(value.clone());
                    continue;
                }
                pending.push(Step::Finish(expr));
                if matches!(
                    expr.view(),
                    ExprView::Add(_) | ExprView::Mul(_) | ExprView::Pow { .. }
                ) {
                    pending.extend(expr.children().iter().rev().map(Step::Visit));
                }
                for condition in expr.domain_conditions() {
                    let DomainCondition::NonZero(operand) = condition else {
                        return Err(GaussianRationalError::UnsupportedExpression);
                    };
                    pending.push(Step::RequireNonzero);
                    pending.push(Step::Visit(operand));
                }
            }
            Step::RequireNonzero => {
                if values.pop().expect("evaluated guard").is_zero() {
                    return Err(GaussianRationalError::DivisionByZero);
                }
            }
            Step::Finish(expr) => {
                let value = finish_node(expr, &mut values, budget)?;
                if let Some(id) = expr.shared_node_id() {
                    shared.insert(id, value.clone());
                }
                values.push(value);
            }
        }
    }
    Ok(values.pop().expect("evaluated root"))
}

fn finish_node(
    expr: &Expr,
    values: &mut Vec<GaussianRational>,
    budget: BitBudget,
) -> Result<GaussianRational, GaussianRationalError> {
    match expr.view() {
        ExprView::Rational(value) => {
            GaussianRational::from_rational(value.clone())?.bounded(budget)
        }
        ExprView::Function { function, args: [] }
            if function.name() == ExactConstant::ImaginaryUnit.name() =>
        {
            GaussianRational::imaginary_unit().bounded(budget)
        }
        ExprView::Pow { exponent, .. } => values
            .pop()
            .expect("evaluated base")
            .pow_with_budget(exponent, budget),
        ExprView::Add(terms) | ExprView::Mul(terms) => {
            let start = values.len() - terms.len();
            let mut operands = values.drain(start..);
            let first = operands.next().expect("nonempty sum or product");
            let add = matches!(expr.view(), ExprView::Add(_));
            operands.try_fold(first, |acc, term| {
                check_cancelled()?;
                (if add { acc + term } else { acc * term }).bounded(budget)
            })
        }
        _ => Err(GaussianRationalError::UnsupportedExpression),
    }
}

fn normalize_component(value: BigRational) -> Result<BigRational, GaussianRationalError> {
    if value.denom().is_zero() {
        return Err(GaussianRationalError::InvalidRationalComponent);
    }
    let (numerator, denominator) = value.into_raw();
    Ok(BigRational::new(numerator, denominator))
}

impl Add for GaussianRational {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        Self::from_normalized_parts(self.real + rhs.real, self.imaginary + rhs.imaginary)
    }
}

impl Sub for GaussianRational {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        Self::from_normalized_parts(self.real - rhs.real, self.imaginary - rhs.imaginary)
    }
}

impl Mul for &GaussianRational {
    type Output = GaussianRational;

    fn mul(self, rhs: Self) -> Self::Output {
        GaussianRational::from_normalized_parts(
            &self.real * &rhs.real - &self.imaginary * &rhs.imaginary,
            &self.real * &rhs.imaginary + &self.imaginary * &rhs.real,
        )
    }
}

impl Mul for GaussianRational {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self::Output {
        <&Self as Mul>::mul(&self, &rhs)
    }
}

impl Neg for GaussianRational {
    type Output = Self;

    fn neg(self) -> Self::Output {
        Self::from_normalized_parts(-self.real, -self.imaginary)
    }
}

/// A small evidence-bearing view of a complex-valued semantic result.
///
/// `Exact` carries a value in `Q(i)`; `Unknown` stands for a complex value for
/// which this slice has no exact representation or proof facts. Unknown facts
/// stay unknown rather than being treated as false or as branch assumptions.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ComplexSemantic {
    /// An exact Gaussian-rational value.
    Exact(GaussianRational),
    /// A complex value whose exact value and relevant facts are not known here.
    Unknown,
}

/// Errors from operations on partially known complex semantic values.
#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
pub enum ComplexSemanticError {
    /// The exact denominator is zero.
    #[error("division by zero in the complex semantic value")]
    DivisionByZero,
    /// The denominator is unknown, so its nonzero condition is unproved.
    #[error("complex denominator is not proven nonzero")]
    DenominatorNotProvenNonzero,
}

impl ComplexSemantic {
    /// Wraps an exact Gaussian-rational value.
    pub fn exact(value: GaussianRational) -> Self {
        Self::Exact(value)
    }

    /// Returns the exact Gaussian-rational value, if known.
    pub fn as_exact(&self) -> Option<&GaussianRational> {
        match self {
            Self::Exact(value) => Some(value),
            Self::Unknown => None,
        }
    }

    /// Returns a proven zero fact, or None when the value is unknown.
    pub fn is_zero(&self) -> Option<bool> {
        self.as_exact().map(GaussianRational::is_zero)
    }

    /// Returns a proven nonzero fact, or None when the value is unknown.
    pub fn is_nonzero(&self) -> Option<bool> {
        self.is_zero().map(|is_zero| !is_zero)
    }

    /// Returns a proven realness fact, or None when the value is unknown.
    pub fn is_real(&self) -> Option<bool> {
        self.as_exact().map(GaussianRational::is_real)
    }

    /// Conjugates an exact value; unknown values remain unknown.
    pub fn conjugate(&self) -> Self {
        match self {
            Self::Exact(value) => Self::Exact(value.conjugate()),
            Self::Unknown => Self::Unknown,
        }
    }

    /// Adds exact values, returning Unknown if either operand is unknown.
    pub fn add(&self, rhs: &Self) -> Self {
        match (self, rhs) {
            (Self::Exact(lhs), Self::Exact(rhs)) => Self::Exact(lhs.clone() + rhs.clone()),
            _ => Self::Unknown,
        }
    }

    /// Multiplies exact values, returning Unknown if either operand is unknown.
    pub fn multiply(&self, rhs: &Self) -> Self {
        match (self, rhs) {
            (Self::Exact(lhs), Self::Exact(rhs)) => Self::Exact(lhs * rhs),
            _ => Self::Unknown,
        }
    }

    /// Divides when the denominator's nonzero condition is established.
    ///
    /// An unknown numerator divided by a known nonzero value stays unknown. An
    /// unknown denominator is rejected rather than silently assuming nonzero.
    pub fn try_div(&self, denominator: &Self) -> Result<Self, ComplexSemanticError> {
        let Self::Exact(denominator) = denominator else {
            return Err(ComplexSemanticError::DenominatorNotProvenNonzero);
        };
        if denominator.is_zero() {
            return Err(ComplexSemanticError::DivisionByZero);
        }
        match self {
            Self::Exact(numerator) => numerator
                .try_div(denominator)
                .map(Self::Exact)
                .map_err(|_| ComplexSemanticError::DivisionByZero),
            Self::Unknown => Ok(Self::Unknown),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rational(numerator: i64, denominator: i64) -> BigRational {
        BigRational::new(numerator.into(), denominator.into())
    }

    fn gaussian(real: (i64, i64), imaginary: (i64, i64)) -> GaussianRational {
        GaussianRational::new(rational(real.0, real.1), rational(imaginary.0, imaginary.1))
            .expect("valid rational components")
    }

    #[test]
    fn expression_round_trip_preserves_exact_parts_and_imaginary_unit() {
        for value in [
            GaussianRational::zero(),
            GaussianRational::from_integer(-8),
            GaussianRational::imaginary_unit(),
            gaussian((0, 1), (-5, 3)),
            gaussian((3, 5), (4, 5)),
        ] {
            assert_eq!(GaussianRational::from_expr(&value.to_expr()), Ok(value));
        }
        let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
        let inverse = Expr::pow(Expr::add([Expr::integer(1), i]), -1).unwrap();
        assert_eq!(
            GaussianRational::from_expr(&inverse),
            Ok(gaussian((1, 2), (-1, 2)))
        );
    }

    #[test]
    fn conversion_rejects_non_field_nodes_and_unproved_guards() {
        let guarded =
            Expr::integer(1).with_domain_condition(DomainCondition::NonZero(Expr::symbol("x")));
        let predicate =
            Expr::integer(1).with_domain_condition(DomainCondition::predicate("unknown", []));
        for unsupported in [
            Expr::symbol("I"),
            Expr::apply("I", [Expr::integer(1)]),
            Expr::pow_rational(Expr::integer(2), rational(1, 2)).unwrap(),
            guarded,
            predicate,
        ] {
            assert_eq!(
                GaussianRational::from_expr(&unsupported),
                Err(GaussianRationalError::UnsupportedExpression)
            );
        }
        let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
        let zero = Expr::add([Expr::integer(1), Expr::pow(i, 2).unwrap()]);
        let invalid = Expr::integer(1).with_domain_condition(DomainCondition::NonZero(zero));
        assert_eq!(
            GaussianRational::from_expr(&invalid),
            Err(GaussianRationalError::DivisionByZero)
        );
    }

    #[test]
    fn shared_power_dag_evaluates_after_exact_cancellation() {
        let mut value = Expr::exact_constant(ExactConstant::ImaginaryUnit);
        for _ in 0..40 {
            value = Expr::add([
                Expr::pow(value.clone(), 2).unwrap(),
                Expr::pow(value, 4).unwrap(),
            ]);
        }
        assert_eq!(
            GaussianRational::from_expr(&value),
            Ok(GaussianRational::zero())
        );
    }

    #[test]
    fn signed_powers_use_the_full_exponent_and_reject_zero_division() {
        let i = GaussianRational::imaginary_unit();
        let exponent = -((BigInt::one() << 1_000_000_usize) + BigInt::one());
        assert_eq!(i.pow_i64(3), Ok(-i.clone()));
        assert_eq!(
            GaussianRational::from_integer(-1).checked_pow(&exponent, None),
            Ok(GaussianRational::from_integer(-1))
        );
        assert_eq!(i.checked_pow(&exponent, Some(1)), Ok(-i.clone()));
        assert_eq!(i.pow_i64(i64::MIN), Ok(GaussianRational::one()));
        assert_eq!(
            GaussianRational::zero().pow_i64(-1),
            Err(GaussianRationalError::DivisionByZero)
        );
        assert_eq!(
            GaussianRational::zero().pow_i64(0),
            Ok(GaussianRational::one())
        );
        let base = gaussian((1, 1), (1, 1));
        assert_eq!(base.norm_sq(), rational(2, 1));
        assert_eq!(base.pow_i64(-3), Ok(gaussian((-1, 4), (-1, 4))));
    }

    #[test]
    fn bit_budgets_are_inclusive_and_apply_to_denominators_and_intermediates() {
        let base = gaussian((1, 1), (1, 1));
        for exponent in [-40, 40] {
            let power = Expr::pow(base.to_expr(), exponent).unwrap();
            assert_eq!(
                GaussianRational::from_expr_with_bit_budget(&power, Some(21)),
                base.pow_i64(exponent)
            );
            assert_eq!(
                GaussianRational::from_expr_with_bit_budget(&power, Some(20)),
                Err(GaussianRationalError::BitBudgetExceeded { limit: 20 })
            );
        }
        let cancelled = Expr::add([
            Expr::pow(base.to_expr(), 40).unwrap(),
            Expr::mul([
                Expr::integer(-1),
                Expr::pow(base.conjugate().to_expr(), 40).unwrap(),
            ]),
        ]);
        assert_eq!(
            GaussianRational::from_expr(&cancelled),
            Ok(GaussianRational::zero())
        );
        assert_eq!(
            GaussianRational::from_expr_with_bit_budget(&cancelled, Some(20)),
            Err(GaussianRationalError::BitBudgetExceeded { limit: 20 })
        );
        // Each component fits in 21 bits, but 2^20 + 0i needs 23 bits in total.
        assert_eq!(
            GaussianRational::from_expr_with_total_bit_budget(&cancelled, 22),
            Err(GaussianRationalError::BitBudgetExceeded { limit: 22 })
        );
        assert_eq!(
            GaussianRational::from_expr_with_total_bit_budget(&cancelled, 23),
            Ok(GaussianRational::zero())
        );
        let huge = BigInt::one() << 100_usize;
        assert_eq!(
            base.checked_pow(&huge, Some(64)),
            Err(GaussianRationalError::BitBudgetExceeded { limit: 64 })
        );
        assert_eq!(
            base.checked_pow(&BigInt::zero(), Some(0)),
            Err(GaussianRationalError::BitBudgetExceeded { limit: 0 })
        );
    }

    #[test]
    fn exact_polynomial_uses_ascending_coefficients_and_validates_raw_rationals() {
        let point = gaussian((1, 1), (2, 1));
        assert_eq!(
            evaluate_exact_polynomial(&[], &point),
            Ok(GaussianRational::zero())
        );
        let coefficients = [rational(1, 2), rational(3, 1), rational(2, 1)];
        assert_eq!(
            evaluate_exact_polynomial(&coefficients, &point),
            Ok(gaussian((-5, 2), (14, 1)))
        );
        let minimal = [rational(5, 1), rational(-2, 1), rational(1, 1)];
        assert_eq!(
            evaluate_exact_polynomial(&minimal, &point),
            Ok(GaussianRational::zero())
        );
        let invalid = [BigRational::new_raw(1.into(), 0.into()), rational(1, 1)];
        assert_eq!(
            evaluate_exact_polynomial(&invalid, &point),
            Err(GaussianRationalError::InvalidRationalComponent)
        );
    }

    #[test]
    fn cancelled_field_operations_preserve_the_cancellation_reason() {
        let token = symrs_core::CancellationToken::new();
        token.cancel();
        let point = GaussianRational::one();
        let cancelled = Err(GaussianRationalError::Cancelled(Cancelled::requested()));
        symrs_core::with_cancellation(&token, || {
            assert_eq!(point.pow_i64(10), cancelled);
            assert_eq!(GaussianRational::from_expr(&point.to_expr()), cancelled);
            assert_eq!(
                evaluate_exact_polynomial(&[rational(1, 2)], &point),
                cancelled
            );
        });
    }

    #[test]
    fn gaussian_rationals_obey_exact_field_arithmetic() {
        let a = gaussian((1, 2), (2, 3));
        let b = gaussian((3, 5), (-1, 4));
        let c = gaussian((-2, 7), (3, 8));
        assert_eq!(a.clone() + b.clone(), gaussian((11, 10), (5, 12)));
        assert_eq!(a.clone() - b.clone(), gaussian((-1, 10), (11, 12)));
        assert_eq!(a.clone() * b.clone(), gaussian((7, 15), (11, 40)));
        assert_eq!(a.clone() + b.clone(), b.clone() + a.clone());
        assert_eq!(a.clone() * b.clone(), b.clone() * a.clone());
        assert_eq!(
            a.clone() * (b.clone() + c.clone()),
            a.clone() * b.clone() + a.clone() * c
        );
        assert_eq!(a.clone() + -a.clone(), GaussianRational::zero());
        assert_eq!(a.clone() * GaussianRational::one(), a);

        let x = gaussian((1, 1), (2, 1));
        let y = gaussian((3, 1), (-1, 1));
        assert_eq!(
            x.clone().try_div(&y).expect("nonzero denominator"),
            gaussian((1, 10), (7, 10))
        );
        assert_eq!(
            x.clone().try_div(&x).expect("nonzero self-divisor"),
            GaussianRational::one()
        );
    }

    #[test]
    fn conjugation_is_an_involution_and_norm_is_real() {
        let value = gaussian((1, 2), (2, 3));
        assert_eq!(value.conjugate().conjugate(), value);
        assert_eq!(
            value.clone() * value.conjugate(),
            GaussianRational::from_rational(rational(25, 36)).expect("valid rational")
        );
        assert_eq!(value.norm_squared(), rational(25, 36));
        assert_eq!(
            GaussianRational::imaginary_unit().conjugate(),
            -GaussianRational::imaginary_unit()
        );
    }

    #[test]
    fn rational_embedding_is_the_real_subfield_embedding() {
        let value = rational(17, 29);
        let embedded = GaussianRational::from_rational(value.clone()).expect("valid rational");
        assert_eq!(embedded.real_part(), &value);
        assert!(embedded.imaginary_part().is_zero());
        assert_eq!(embedded.as_rational(), Some(&value));
        assert!(embedded.is_real());
        assert_eq!(
            embedded * GaussianRational::imaginary_unit(),
            GaussianRational::new(BigRational::zero(), value).expect("valid components")
        );
    }

    #[test]
    fn constructor_canonicalizes_raw_rationals_and_rejects_zero_denominators() {
        let unreduced = BigRational::new_raw(2.into(), 4.into());
        let canonical = GaussianRational::new(unreduced, BigRational::zero())
            .expect("nonzero component denominator");
        assert_eq!(canonical.real_part(), &rational(1, 2));

        let invalid = BigRational::new_raw(1.into(), 0.into());
        assert_eq!(
            GaussianRational::new(invalid, BigRational::zero()),
            Err(GaussianRationalError::InvalidRationalComponent)
        );
    }

    #[test]
    fn exact_division_rejects_zero_and_semantic_division_requires_nonzero_proof() {
        let value = GaussianRational::one();
        assert_eq!(
            value.try_div(&GaussianRational::zero()),
            Err(GaussianRationalError::DivisionByZero)
        );
        assert_eq!(
            ComplexSemantic::exact(value.clone())
                .try_div(&ComplexSemantic::exact(GaussianRational::zero())),
            Err(ComplexSemanticError::DivisionByZero)
        );
        assert_eq!(
            ComplexSemantic::exact(value).try_div(&ComplexSemantic::Unknown),
            Err(ComplexSemanticError::DenominatorNotProvenNonzero)
        );
    }

    #[test]
    fn unknown_complex_values_do_not_prove_branch_sensitive_facts() {
        let unknown = ComplexSemantic::Unknown;
        assert_eq!(unknown.is_zero(), None);
        assert_eq!(unknown.is_nonzero(), None);
        assert_eq!(unknown.is_real(), None);
        assert_eq!(unknown.conjugate(), ComplexSemantic::Unknown);
        assert_eq!(
            unknown.try_div(&ComplexSemantic::Unknown),
            Err(ComplexSemanticError::DenominatorNotProvenNonzero)
        );
    }
}
