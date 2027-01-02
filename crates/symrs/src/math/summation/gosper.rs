//! Exact Gosper summation for univariate rational shift quotients.

use std::collections::HashMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use symrs_algebra::linear::{
    CheckedRational, MatrixField, exact_field::FieldError, normal_forms::DenseMatrix,
};
use thiserror::Error;

use crate::Symbol;
use crate::math::rational_function::{RationalFunction, RationalFunctionError};
use crate::math::univariate::{PolynomialConversionError, UniPolynomial, VariableMismatch};

/// Resource limits for exact rational Gosper summation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GosperLimits {
    /// Maximum degree of any polynomial used by the algorithm.
    pub max_degree: usize,
    /// Maximum positive integer shift tested when constructing Gosper normal form.
    pub max_shift_search: usize,
    /// Maximum number of entries in the augmented polynomial-coefficient system.
    pub max_linear_system_entries: usize,
    /// Maximum numerator or denominator bit length for exact coefficients.
    pub max_coefficient_bits: u64,
}

impl GosperLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_degree: usize::MAX,
            max_shift_search: usize::MAX,
            max_linear_system_entries: usize::MAX,
            max_coefficient_bits: u64::MAX,
        }
    }

    #[must_use]
    pub const fn with_max_degree(mut self, value: usize) -> Self {
        self.max_degree = value;
        self
    }

    #[must_use]
    pub const fn with_max_shift_search(mut self, value: usize) -> Self {
        self.max_shift_search = value;
        self
    }

    #[must_use]
    pub const fn with_max_linear_system_entries(mut self, value: usize) -> Self {
        self.max_linear_system_entries = value;
        self
    }

    #[must_use]
    pub const fn with_max_coefficient_bits(mut self, value: u64) -> Self {
        self.max_coefficient_bits = value;
        self
    }
}

impl Default for GosperLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

/// An unsupported input to the rational-shift Gosper core.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum GosperUnsupported {
    /// A zero rational function cannot be the shift quotient of a nonzero term.
    #[error("the zero rational function is not a supported shift quotient")]
    ZeroShiftQuotient,
    /// The shift quotient depends on a variable other than the selected index.
    #[error("shift quotient also depends on unsupported variable {0}")]
    OtherVariable(String),
}

/// A resource that bounded the exact Gosper computation.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum GosperResource {
    /// A polynomial degree exceeded the configured limit.
    #[error("polynomial degree {degree} exceeds limit {maximum}")]
    Degree { degree: usize, maximum: usize },
    /// A root-bound-driven integer shift search exceeded the configured limit.
    #[error("normal-form shift search exceeds limit {maximum}")]
    ShiftSearch { maximum: usize },
    /// The exact coefficient system exceeded the configured entry limit.
    #[error("coefficient system has {entries} entries, exceeding limit {maximum}")]
    LinearSystem { entries: usize, maximum: usize },
    /// An exact rational coefficient exceeded the configured size limit.
    #[error("coefficient needs {bits} bits, exceeding limit {maximum}")]
    CoefficientBits { bits: u64, maximum: u64 },
}

/// Outcomes and failures from rational-shift Gosper summation.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum GosperError {
    /// The caller interrupted exact summation.
    #[error(transparent)]
    Cancelled(#[from] crate::Cancelled),
    /// The coefficient matrix cannot be represented in memory.
    #[error(transparent)]
    Shape(#[from] symrs_algebra::linear::normal_forms::MatrixShapeError),
    /// No rational multiplier satisfies R(k)u(k+1)-u(k)=1.
    /// This is a proven absence result when the input is supported and no
    /// resource limit was reached.
    #[error("no rational hypergeometric antidifference exists within the Gosper degree bound")]
    NoRationalAntidifference { degree_bound: Option<usize> },
    /// The exact rational-shift core does not support this input.
    #[error("unsupported Gosper input: {0}")]
    Unsupported(#[from] GosperUnsupported),
    /// A configured exact-computation limit was reached.
    #[error("Gosper resource limit: {0}")]
    ResourceLimit(#[from] GosperResource),
    /// Existing exact rational-function arithmetic failed.
    #[error(transparent)]
    RationalFunction(#[from] RationalFunctionError),
    /// A failed internal identity indicates a defect rather than a negative result.
    #[error("internal Gosper certificate construction invariant failed")]
    InvalidCertificate,
}

#[derive(Clone, Debug)]
struct GosperNormalForm {
    a: UniPolynomial,
    b: UniPolynomial,
    c: UniPolynomial,
    shift_search_bound: usize,
}

/// Exact certificate for a rational hypergeometric antidifference multiplier.
///
/// The stored rational function multiplier satisfies
/// ratio(k) * multiplier(k+1) - multiplier(k) == 1 in Q(k). The normal-form
/// decomposition and its bounded shift-coprimality check are retained so that
/// verify independently checks the algorithm's output.
#[derive(Clone, Debug)]
pub struct GosperCertificate {
    ratio: RationalFunction,
    variable: Symbol,
    multiplier: RationalFunction,
    normal_form: GosperNormalForm,
    polynomial: UniPolynomial,
    degree_bound: usize,
}

impl GosperCertificate {
    /// Returns the normalized rational shift quotient.
    pub fn shift_quotient(&self) -> &RationalFunction {
        &self.ratio
    }

    /// Returns the rational multiplier u(k) in the antidifference u(k)f(k).
    pub fn multiplier(&self) -> &RationalFunction {
        &self.multiplier
    }

    /// Returns the index variable used by the certificate.
    pub fn variable(&self) -> &Symbol {
        &self.variable
    }

    /// Returns the polynomial degree bound used by the exact linear system.
    pub fn polynomial_degree_bound(&self) -> usize {
        self.degree_bound
    }

    /// Verifies the normal form, polynomial equation, and rational difference identity.
    pub fn verify(&self) -> bool {
        verify_certificate(self)
    }
}

/// Canonicalizes and validates a rational shift quotient in one index variable.
///
/// RationalFunction values are already reduced over Q; this function makes
/// the normalization boundary explicit and rejects multivariate quotients.
/// Algebraically canceled source-expression holes are not retained by this API.
///
/// # Errors
/// Returns GosperError::Unsupported for zero or multivariate input and
/// propagates exact polynomial normalization errors.
pub fn normalize_shift_quotient(
    ratio: &RationalFunction,
    variable: &Symbol,
) -> Result<RationalFunction, GosperError> {
    if ratio.is_zero() {
        return Err(GosperUnsupported::ZeroShiftQuotient.into());
    }
    UniPolynomial::sparse_degree(ratio.numerator(), variable)
        .map_err(|VariableMismatch(name)| GosperUnsupported::OtherVariable(name))?;
    UniPolynomial::sparse_degree(ratio.denominator(), variable)
        .map_err(|VariableMismatch(name)| GosperUnsupported::OtherVariable(name))?;
    // RationalFunction values are already canonically reduced; cloning avoids
    // repeating sparse GCD work before the resource-bounded conversion below.
    Ok(ratio.clone())
}

/// Finds a rational u(k) satisfying R(k)u(k+1)-u(k)=1 when one exists.
///
/// The complete Gosper normal-form algorithm is applied to a nonzero element
/// of Q(k). An exact polynomial coefficient system then decides whether a
/// solution exists. The default resource limits are documented by
/// GosperLimits; a resource failure is never reported as non-summability.
///
/// # Errors
/// Returns NoRationalAntidifference only after the supported, bounded exact
/// decision procedure proves there is no rational multiplier. Unsupported
/// input and resource exhaustion have distinct error variants.
pub fn gosper_antidifference(
    ratio: &RationalFunction,
    variable: &Symbol,
) -> Result<GosperCertificate, GosperError> {
    gosper_antidifference_with_limits(ratio, variable, &GosperLimits::default())
}

/// Limit-configurable form of gosper_antidifference.
pub fn gosper_antidifference_with_limits(
    ratio: &RationalFunction,
    variable: &Symbol,
    limits: &GosperLimits,
) -> Result<GosperCertificate, GosperError> {
    crate::check_cancelled()?;
    let ratio = normalize_shift_quotient(ratio, variable)?;
    let a = univariate_polynomial(ratio.numerator(), variable, limits)?;
    let b = univariate_polynomial(ratio.denominator(), variable, limits)?;
    check_polynomial(&a, limits)?;
    check_polynomial(&b, limits)?;

    let normal_form = gosper_normal_form(a, b, limits)?;
    let Some(degree_bound) =
        polynomial_degree_bound(&normal_form.a, &normal_form.b, &normal_form.c)
    else {
        return Err(GosperError::NoRationalAntidifference { degree_bound: None });
    };
    if degree_bound > limits.max_degree {
        return Err(GosperResource::Degree {
            degree: degree_bound,
            maximum: limits.max_degree,
        }
        .into());
    }

    let polynomial = solve_polynomial_equation(&normal_form, degree_bound, limits)?.ok_or(
        GosperError::NoRationalAntidifference {
            degree_bound: Some(degree_bound),
        },
    )?;
    let b_shifted = normal_form.b.shift(-1);
    let multiplier = b_shifted
        .mul(&polynomial)
        .to_rational_function(&normal_form.c, variable)?;
    let certificate = GosperCertificate {
        ratio,
        variable: variable.clone(),
        multiplier,
        normal_form,
        polynomial,
        degree_bound,
    };
    if !certificate.verify() {
        return Err(GosperError::InvalidCertificate);
    }
    Ok(certificate)
}

/// Shifts a rational function by replacing k with k + amount.
pub(super) fn shift_rational_function(
    function: &RationalFunction,
    variable: &Symbol,
    amount: i64,
) -> Result<RationalFunction, RationalFunctionError> {
    let shifted_variable = RationalFunction::variable(variable.clone()).add(
        &RationalFunction::from_rational(BigRational::from_integer(BigInt::from(amount))),
    )?;
    function.substitute(&HashMap::from([(variable.clone(), shifted_variable)]))
}

fn univariate_polynomial(
    polynomial: &crate::Polynomial,
    variable: &Symbol,
    limits: &GosperLimits,
) -> Result<UniPolynomial, GosperError> {
    UniPolynomial::from_polynomial(polynomial, variable, limits.max_degree).map_err(|error| {
        match error {
            PolynomialConversionError::VariableMismatch(VariableMismatch(name)) => {
                GosperError::Unsupported(GosperUnsupported::OtherVariable(name))
            }
            PolynomialConversionError::DegreeLimit { degree, maximum } => {
                GosperError::ResourceLimit(GosperResource::Degree { degree, maximum })
            }
        }
    })
}

fn gosper_normal_form(
    mut a: UniPolynomial,
    mut b: UniPolynomial,
    limits: &GosperLimits,
) -> Result<GosperNormalForm, GosperError> {
    let mut c = UniPolynomial::one();
    loop {
        let shift_search_bound = shift_search_bound(&a, &b, limits)?;
        let mut extracted = false;
        for shift in 1..=shift_search_bound {
            crate::check_cancelled()?;
            let shift = i64::try_from(shift).map_err(|_| {
                GosperError::ResourceLimit(GosperResource::ShiftSearch {
                    maximum: limits.max_shift_search,
                })
            })?;
            let common = a.gcd(&b.shift(shift));
            if common.degree().is_none_or(|degree| degree == 0) {
                continue;
            }
            let denominator_factor = common.shift(-shift);
            let Some(next_a) = a.exact_quotient(&common) else {
                return Err(GosperError::InvalidCertificate);
            };
            let Some(next_b) = b.exact_quotient(&denominator_factor) else {
                return Err(GosperError::InvalidCertificate);
            };
            let mut next_c = c;
            for offset in 1..=shift {
                next_c = next_c.mul(&common.shift(-offset));
                check_polynomial(&next_c, limits)?;
            }
            a = next_a;
            b = next_b;
            c = next_c;
            check_polynomial(&a, limits)?;
            check_polynomial(&b, limits)?;
            extracted = true;
            break;
        }
        if !extracted {
            return Ok(GosperNormalForm {
                a,
                b,
                c,
                shift_search_bound,
            });
        }
    }
}

fn shift_search_bound(
    a: &UniPolynomial,
    b: &UniPolynomial,
    limits: &GosperLimits,
) -> Result<usize, GosperError> {
    // A constant has no nontrivial common factor with any shift of the other polynomial.
    if a.degree() == Some(0) || b.degree() == Some(0) {
        return Ok(0);
    }
    let bound = cauchy_root_bound(a)? + cauchy_root_bound(b)?;
    let floor = bound.numer() / bound.denom();
    let shift_bound = floor.to_usize().ok_or(GosperResource::ShiftSearch {
        maximum: limits.max_shift_search,
    })?;
    if shift_bound > limits.max_shift_search {
        return Err(GosperResource::ShiftSearch {
            maximum: limits.max_shift_search,
        }
        .into());
    }
    Ok(shift_bound)
}

pub(super) fn cauchy_root_bound(
    polynomial: &UniPolynomial,
) -> Result<BigRational, crate::Cancelled> {
    let Some(degree) = polynomial.degree().filter(|&degree| degree > 0) else {
        return Ok(BigRational::zero());
    };
    let leading = polynomial.coefficient(degree).abs();
    let mut maximum = BigRational::zero();
    for i in 0..degree {
        crate::check_cancelled()?;
        maximum = maximum.max(polynomial.coefficient(i).abs());
    }
    Ok(BigRational::one() + maximum / leading)
}

fn polynomial_degree_bound(
    a: &UniPolynomial,
    b: &UniPolynomial,
    c: &UniPolynomial,
) -> Option<usize> {
    let degree_a = a.degree()?;
    let degree_b = b.degree()?;
    let degree_c = c.degree()?;
    let maximum_degree = degree_a.max(degree_b);
    let equal_leading_terms =
        degree_a == degree_b && a.leading_coefficient() == b.leading_coefficient();
    let adjusted = degree_c as i64 - maximum_degree as i64 + i64::from(equal_leading_terms);
    usize::try_from(adjusted).ok()
}

fn solve_polynomial_equation(
    normal_form: &GosperNormalForm,
    degree_bound: usize,
    limits: &GosperLimits,
) -> Result<Option<UniPolynomial>, GosperError> {
    // For a geometric term the coefficient equation is a σ(P) − b P = c.
    // The free constant at a=b is fixed to zero, giving the primitive k for 1.
    if normal_form.a.degree() == Some(0)
        && normal_form.b.degree() == Some(0)
        && normal_form.c.degree() == Some(0)
    {
        let a = normal_form.a.coefficient(0);
        let b = normal_form.b.coefficient(0);
        let c = normal_form.c.coefficient(0);
        let polynomial = if a == b {
            UniPolynomial::monomial(1, c / a)
        } else {
            UniPolynomial::constant(c / (a - b))
        };
        check_polynomial(&polynomial, limits)?;
        return Ok(Some(polynomial));
    }

    let mut columns = Vec::with_capacity(degree_bound + 1);
    let b_shifted = normal_form.b.shift(-1);
    for degree in 0..=degree_bound {
        crate::check_cancelled()?;
        let basis = UniPolynomial::monomial(degree, BigRational::one());
        let left = normal_form
            .a
            .mul(&basis.shift(1))
            .sub(&b_shifted.mul(&basis));
        check_polynomial(&left, limits)?;
        columns.push(left);
    }
    let equation_degree = columns
        .iter()
        .filter_map(UniPolynomial::degree)
        .chain(normal_form.c.degree())
        .max()
        .unwrap_or(0);
    if equation_degree > limits.max_degree {
        return Err(GosperResource::Degree {
            degree: equation_degree,
            maximum: limits.max_degree,
        }
        .into());
    }
    let row_count = equation_degree + 1;
    let column_count = degree_bound + 1;
    let entries = row_count
        .checked_mul(column_count + 1)
        .ok_or(GosperResource::LinearSystem {
            entries: usize::MAX,
            maximum: limits.max_linear_system_entries,
        })?;
    if entries > limits.max_linear_system_entries {
        return Err(GosperResource::LinearSystem {
            entries,
            maximum: limits.max_linear_system_entries,
        }
        .into());
    }

    let augmented = DenseMatrix::from_fn(row_count, column_count + 1, |row, col| {
        if col == column_count {
            normal_form.c.coefficient(row)
        } else {
            columns[col].coefficient(row)
        }
    })?;
    let field = CheckedRational::new(|value| check_rational(value, limits));
    let reduced = field
        .rref_augmented(augmented, column_count)
        .map_err(|error| match error {
            FieldError::Cancelled(e) => GosperError::Cancelled(e),
            FieldError::Arithmetic(e) => e,
            FieldError::Shape(e) => GosperError::Shape(e),
            FieldError::NonUnit => GosperError::InvalidCertificate,
        })?;
    if (reduced.pivots.len()..row_count).any(|i| !reduced.matrix[(i, column_count)].is_zero()) {
        return Ok(None);
    }
    let mut solution = vec![BigRational::zero(); column_count];
    for (row, column) in reduced.pivots.into_iter().enumerate() {
        solution[column] = reduced.matrix[(row, column_count)].clone();
    }
    let polynomial = UniPolynomial::from_coefficients(solution);
    check_polynomial(&polynomial, limits)?;
    let identity = normal_form
        .a
        .mul(&polynomial.shift(1))
        .sub(&b_shifted.mul(&polynomial));
    Ok((identity == normal_form.c).then_some(polynomial))
}

fn verify_certificate(certificate: &GosperCertificate) -> bool {
    let normal_form = &certificate.normal_form;
    if certificate.ratio.is_zero()
        || normal_form.a.is_zero()
        || normal_form.b.is_zero()
        || normal_form.c.is_zero()
    {
        return false;
    }
    if UniPolynomial::sparse_degree(certificate.ratio.numerator(), &certificate.variable).is_err()
        || UniPolynomial::sparse_degree(certificate.ratio.denominator(), &certificate.variable)
            .is_err()
    {
        return false;
    }
    let (Ok(a), Ok(b), Ok(c)) = (
        normal_form
            .a
            .to_rational_function(&UniPolynomial::one(), &certificate.variable),
        normal_form
            .b
            .to_rational_function(&UniPolynomial::one(), &certificate.variable),
        normal_form
            .c
            .to_rational_function(&UniPolynomial::one(), &certificate.variable),
    ) else {
        return false;
    };
    let (Ok(c_shift), Ok(b_shift)) = (
        normal_form
            .c
            .shift(1)
            .to_rational_function(&UniPolynomial::one(), &certificate.variable),
        normal_form
            .b
            .shift(-1)
            .to_rational_function(&UniPolynomial::one(), &certificate.variable),
    ) else {
        return false;
    };
    let Ok(normalized_ratio) = a
        .div(&b)
        .and_then(|left| c_shift.div(&c).and_then(|right| left.mul(&right)))
    else {
        return false;
    };
    if normalized_ratio != certificate.ratio {
        return false;
    }
    if normal_form
        .a
        .gcd(&normal_form.b)
        .degree()
        .is_some_and(|degree| degree > 0)
    {
        return false;
    }

    let expected_bound = shift_search_bound(
        &normal_form.a,
        &normal_form.b,
        &GosperLimits {
            max_shift_search: normal_form.shift_search_bound,
            ..GosperLimits::default()
        },
    );
    if !matches!(expected_bound, Ok(bound) if bound == normal_form.shift_search_bound) {
        return false;
    }
    for shift in 1..=normal_form.shift_search_bound {
        let Ok(shift) = i64::try_from(shift) else {
            return false;
        };
        if normal_form
            .a
            .gcd(&normal_form.b.shift(shift))
            .degree()
            .is_some_and(|d| d > 0)
        {
            return false;
        }
    }
    if polynomial_degree_bound(&normal_form.a, &normal_form.b, &normal_form.c)
        != Some(certificate.degree_bound)
        || certificate
            .polynomial
            .degree()
            .is_some_and(|degree| degree > certificate.degree_bound)
    {
        return false;
    }
    let polynomial_identity = normal_form
        .a
        .mul(&certificate.polynomial.shift(1))
        .sub(&normal_form.b.shift(-1).mul(&certificate.polynomial));
    if polynomial_identity != normal_form.c {
        return false;
    }
    let Ok(polynomial) = certificate
        .polynomial
        .to_rational_function(&UniPolynomial::one(), &certificate.variable)
    else {
        return false;
    };
    let Ok(expected_multiplier) = b_shift
        .mul(&polynomial)
        .and_then(|numerator| numerator.div(&c))
    else {
        return false;
    };
    if expected_multiplier != certificate.multiplier {
        return false;
    }
    let Ok(shifted_multiplier) =
        shift_rational_function(&certificate.multiplier, &certificate.variable, 1)
    else {
        return false;
    };
    certificate
        .ratio
        .mul(&shifted_multiplier)
        .and_then(|left| left.sub(&certificate.multiplier))
        .is_ok_and(|difference| difference.is_one())
}

fn check_polynomial(polynomial: &UniPolynomial, limits: &GosperLimits) -> Result<(), GosperError> {
    if let Some(degree) = polynomial.degree()
        && degree > limits.max_degree
    {
        return Err(GosperResource::Degree {
            degree,
            maximum: limits.max_degree,
        }
        .into());
    }
    let bits = polynomial.coefficient_bits();
    if bits > limits.max_coefficient_bits {
        return Err(GosperResource::CoefficientBits {
            bits,
            maximum: limits.max_coefficient_bits,
        }
        .into());
    }
    Ok(())
}

fn check_rational(value: &BigRational, limits: &GosperLimits) -> Result<(), GosperError> {
    let bits = value.numer().bits().max(value.denom().bits());
    if bits > limits.max_coefficient_bits {
        return Err(GosperResource::CoefficientBits {
            bits,
            maximum: limits.max_coefficient_bits,
        }
        .into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    use crate::Expr;
    use crate::Polynomial;
    use crate::polynomial::Monomial;

    fn variable(name: &str) -> (Symbol, RationalFunction) {
        let symbol = Symbol::new(name);
        let expression = Expr::symbol(name);
        let rational = RationalFunction::from_expr_algebraic(&expression).expect("symbol");
        (symbol, rational)
    }

    fn ratio_over_x(x: &RationalFunction, numerator: i64, denominator: i64) -> RationalFunction {
        let numerator = x
            .add(&RationalFunction::from_rational(BigRational::from_integer(
                BigInt::from(numerator),
            )))
            .expect("numerator");
        let denominator = x
            .add(&RationalFunction::from_rational(BigRational::from_integer(
                BigInt::from(denominator),
            )))
            .expect("denominator");
        numerator.div(&denominator).expect("nonzero denominator")
    }

    #[test]
    fn gosper_certificate_verifies_forward_and_backward_shift_factors() {
        let (k, x) = variable("k");
        let ratios = [
            x.div(
                &x.add(&RationalFunction::from_rational(BigRational::from_integer(
                    BigInt::from(2),
                )))
                .expect("k+2"),
            )
            .expect("ratio"),
            x.add(&RationalFunction::one())
                .expect("k+1")
                .div(&x)
                .expect("ratio"),
            ratio_over_x(&x, 3, 1),
        ];
        for ratio in ratios {
            let certificate = gosper_antidifference(&ratio, &k).expect("summable ratio");
            assert!(certificate.verify());
            let shifted = shift_rational_function(certificate.multiplier(), &k, 1)
                .expect("shifted multiplier");
            assert_eq!(
                ratio
                    .mul(&shifted)
                    .expect("product")
                    .sub(certificate.multiplier())
                    .expect("difference"),
                RationalFunction::one()
            );
        }
    }

    #[test]
    fn gosper_normal_form_extracts_a_two_step_shift_chain() {
        let (k, x) = variable("k");
        let ratio = ratio_over_x(&x, 3, 1);
        let certificate = gosper_antidifference(&ratio, &k).expect("summable ratio");
        let normal_form = &certificate.normal_form;
        assert_eq!(normal_form.c.degree(), Some(2));
        assert!(
            normal_form
                .a
                .gcd(&normal_form.b.shift(1))
                .degree()
                .is_none_or(|d| d == 0)
        );
        assert!(certificate.verify());
    }

    #[test]
    fn nonsummable_and_unsupported_inputs_remain_distinct() {
        let (k, x) = variable("k");
        assert!(matches!(
            gosper_antidifference(&x, &k),
            Err(GosperError::NoRationalAntidifference { .. })
        ));
        assert!(matches!(
            normalize_shift_quotient(&RationalFunction::zero(), &k),
            Err(GosperError::Unsupported(
                GosperUnsupported::ZeroShiftQuotient
            ))
        ));
        let y = RationalFunction::variable(Symbol::new("y"));
        let multivariate = x.add(&y).expect("sum");
        assert!(matches!(
            gosper_antidifference(&multivariate, &k),
            Err(GosperError::Unsupported(GosperUnsupported::OtherVariable(
                _
            )))
        ));
    }

    #[test]
    fn polynomial_ratio_needs_no_shift_search_even_for_large_root_bounds() {
        let k = Symbol::new("k");
        let x = Expr::symbol("k");
        let ratio = Expr::pow(&x + 1, 128).unwrap() * Expr::pow(&x + 2, 128).unwrap();
        let ratio = RationalFunction::from_expr_algebraic(&ratio).unwrap();
        let limits = GosperLimits::default().with_max_shift_search(0);
        assert!(matches!(
            gosper_antidifference_with_limits(&ratio, &k, &limits),
            Err(GosperError::NoRationalAntidifference { degree_bound: None })
        ));
    }

    #[test]
    fn shift_search_and_degree_limits_are_not_misreported_as_absence() {
        let (k, x) = variable("k");
        let ratio = ratio_over_x(&x, 3, 1);
        let limits = GosperLimits {
            max_shift_search: 1,
            ..GosperLimits::default()
        };
        assert!(matches!(
            gosper_antidifference_with_limits(&ratio, &k, &limits),
            Err(GosperError::ResourceLimit(
                GosperResource::ShiftSearch { .. }
            ))
        ));
        let limits = GosperLimits {
            max_degree: 0,
            ..GosperLimits::default()
        };
        assert!(matches!(
            gosper_antidifference_with_limits(&ratio, &k, &limits),
            Err(GosperError::ResourceLimit(GosperResource::Degree { .. }))
        ));
    }

    #[test]
    fn sparse_high_degree_is_limited_before_dense_conversion() {
        let k = Symbol::new("k");
        let polynomial = Polynomial {
            variables: vec![k.clone()],
            terms: BTreeMap::from([(
                Monomial(vec![u32::MAX].into_boxed_slice()),
                BigRational::one(),
            )]),
        };
        let ratio = RationalFunction::from_polynomial(polynomial);

        assert!(normalize_shift_quotient(&ratio, &k).is_ok());
        assert!(matches!(
            gosper_antidifference_with_limits(
                &ratio,
                &k,
                &GosperLimits {
                    max_degree: 64,
                    ..GosperLimits::default()
                }
            ),
            Err(GosperError::ResourceLimit(GosperResource::Degree {
                degree,
                maximum: 64
            })) if degree == u32::MAX as usize
        ));
    }

    #[test]
    fn unit_ratio_has_a_free_constant_and_honors_cancellation() {
        let (k, x) = variable("k");
        let ratio = RationalFunction::one();
        let certificate = gosper_antidifference(&ratio, &k).unwrap();
        assert_eq!(certificate.multiplier(), &x);
        let token = crate::CancellationToken::new();
        token.cancel();
        assert!(matches!(
            crate::with_cancellation(&token, || gosper_antidifference(&ratio, &k)),
            Err(GosperError::Cancelled(_))
        ));
    }

    #[test]
    fn geometric_terms_do_not_allocate_an_augmented_matrix() {
        let (k, _) = variable("k");
        let limits = GosperLimits::default().with_max_linear_system_entries(0);
        for q in [1, -1, 2] {
            let ratio = RationalFunction::from_rational(BigRational::from_integer(q.into()));
            let cert = gosper_antidifference_with_limits(&ratio, &k, &limits).unwrap();
            assert!(cert.verify());
        }
    }

    #[test]
    fn constant_shift_quotient_has_constant_multiplier_unless_unit() {
        let k = Symbol::new("k");
        let ratio = RationalFunction::from_rational(BigRational::from_integer(BigInt::from(2)));
        let certificate = gosper_antidifference(&ratio, &k).expect("geometric sequence");
        assert_eq!(
            certificate.multiplier().as_rational(),
            Some(BigRational::one())
        );
        assert!(certificate.verify());
    }
}
