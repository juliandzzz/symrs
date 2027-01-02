//! Exact univariate resultants and discriminants over sparse rational polynomials.
//!
//! The selected elimination variable is explicit. Inputs are plain sparse
//! polynomials over Q; all other variables are retained as polynomial
//! parameters in the result.

#[path = "modular_resultant.rs"]
mod modular_resultant;

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use thiserror::Error;

use super::sparse::split_variable;
use crate::linear::exact_field::FieldError;
use crate::linear::normal_forms::DenseMatrix;
use crate::linear::{CanonicalRing, ExactDivRing, RingContext, fraction_free};
use crate::polynomial::Monomial;
use crate::rational_function::exact_quotient;
use crate::{Polynomial, PolynomialError, RationalFunctionError, Symbol};

/// Deterministic size limits for exact elimination.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EliminationLimits {
    /// Maximum dimension when constructing a Sylvester matrix.
    pub max_sylvester_dimension: usize,
    /// Maximum number of sparse terms in either input polynomial.
    pub max_input_terms: usize,
    /// Maximum conservative term-count bound before intermediate addition or
    /// multiplication, and maximum terms in a stored intermediate polynomial.
    pub max_intermediate_terms: usize,
}

impl Default for EliminationLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl EliminationLimits {
    /// Removes configured work budgets. Representation and allocation checks still apply.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_sylvester_dimension: usize::MAX,
            max_input_terms: usize::MAX,
            max_intermediate_terms: usize::MAX,
        }
    }

    /// Sets the Sylvester dimension budget.
    #[must_use]
    pub const fn with_max_sylvester_dimension(mut self, value: usize) -> Self {
        self.max_sylvester_dimension = value;
        self
    }

    /// Sets the input terms budget.
    #[must_use]
    pub const fn with_max_input_terms(mut self, value: usize) -> Self {
        self.max_input_terms = value;
        self
    }

    /// Sets the intermediate terms budget.
    #[must_use]
    pub const fn with_max_intermediate_terms(mut self, value: usize) -> Self {
        self.max_intermediate_terms = value;
        self
    }
}

/// A finite resource bound that can stop an exact elimination.
#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
pub enum EliminationResource {
    /// The selected-variable degree sum exceeds the configured bound.
    #[error("Sylvester matrix dimension")]
    SylvesterDimension,
    /// An input polynomial has too many sparse terms.
    #[error("input polynomial term count")]
    InputTerms,
    /// Sparse intermediate arithmetic exceeds its configured term bound.
    #[error("intermediate polynomial term count")]
    IntermediateTerms,
}

/// Errors from exact resultant and discriminant computations.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum EliminationError {
    /// The active cancellation token or deadline stopped this computation.
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    /// An exact-polynomial arithmetic invariant or exponent bound failed.
    #[error(transparent)]
    Polynomial(#[from] PolynomialError),
    /// Existing exact polynomial GCD/normalization could not complete.
    #[error(transparent)]
    RationalFunction(#[from] RationalFunctionError),
    /// The computation exceeded one of its explicit sparse work bounds.
    #[error("exact elimination exceeded {resource} limit {limit}")]
    ResourceLimit {
        /// The exhausted resource.
        resource: EliminationResource,
        /// The configured maximum.
        limit: usize,
    },
    /// The fraction-free determinant encountered a violated algebraic invariant.
    #[error("resultant determinant invariant failed: {0}")]
    Invariant(&'static str),
}

/// Computes the resultant of left and right with respect to the named variable.
///
/// The result is a sparse polynomial over Q using input variables other than
/// variable (possibly none if they cancel). A symbol absent from the inputs is
/// treated as a constant coefficient variable. The resultant uses the Sylvester determinant
/// convention: nonzero constants c and d have resultant 1, a nonzero constant
/// c and degree-n polynomial have resultant c^n, and if either input is zero
/// the result is zero.
///
/// For nonzero positive-degree inputs, over the fraction field of the other
/// variables the result is zero exactly when the polynomials have a common
/// factor over its algebraic closure. The polynomial-parameter result is the
/// generic-degree resultant: a later specialization that lowers an input
/// degree need not equal the resultant recomputed after that degree drop.
///
/// Constants and linear inputs use sparse powering or homogeneous evaluation
/// instead of allocating a Sylvester matrix. Higher degrees use certified
/// modular interpolation unless the parameter box favors sparse Bareiss.
///
/// # Errors
/// Returns EliminationError::ResourceLimit when a configured bound is
/// exceeded, or an exact arithmetic error if an internal sparse operation
/// cannot be represented.
pub fn resultant(
    left: &Polynomial,
    right: &Polynomial,
    variable: &Symbol,
) -> Result<Polynomial, EliminationError> {
    resultant_with_limits(left, right, variable, &EliminationLimits::default())
}

/// Computes a resultant using caller-supplied finite work limits.
pub fn resultant_with_limits(
    left: &Polynomial,
    right: &Polynomial,
    variable: &Symbol,
    limits: &EliminationLimits,
) -> Result<Polynomial, EliminationError> {
    symrs_core::check_cancelled()?;
    check_input_terms(left, limits)?;
    check_input_terms(right, limits)?;
    if left.is_zero() || right.is_zero() {
        return Ok(Polynomial::zero());
    }

    let left_coefficients = split_variable(left, variable)?;
    let right_coefficients = split_variable(right, variable)?;
    let left_degree = degree(&left_coefficients).ok_or(EliminationError::Invariant(
        "nonzero left input has no coefficient",
    ))?;
    let right_degree = degree(&right_coefficients).ok_or(EliminationError::Invariant(
        "nonzero right input has no coefficient",
    ))?;
    let result = if left_degree == 0 && right_degree == 0 {
        Polynomial::one()
    } else if left_degree == 0 {
        polynomial_power(coefficient(&left_coefficients, 0), right_degree, limits)?
    } else if right_degree == 0 {
        polynomial_power(coefficient(&right_coefficients, 0), left_degree, limits)?
    } else if left_degree == 1 {
        linear_resultant(&left_coefficients, &right_coefficients, limits)?
    } else if right_degree == 1 {
        let result = linear_resultant(&right_coefficients, &left_coefficients, limits)?;
        if left_degree % 2 == 0 {
            result
        } else {
            -result
        }
    } else {
        let dimension = u64::from(left_degree) + u64::from(right_degree);
        if dimension > limits.max_sylvester_dimension as u64 {
            return Err(EliminationError::ResourceLimit {
                resource: EliminationResource::SylvesterDimension,
                limit: limits.max_sylvester_dimension,
            });
        }
        if let Some(result) = modular_resultant::resultant(&left_coefficients, &right_coefficients)?
        {
            check_intermediate_terms(&result, limits)?;
            result
        } else {
            let matrix = sylvester_matrix(
                &left_coefficients,
                left_degree,
                &right_coefficients,
                right_degree,
            )?;
            bareiss_determinant(&matrix, limits)?
        }
    };
    Ok(compact_support(result))
}

fn linear_resultant(
    linear: &BTreeMap<u32, Polynomial>,
    other: &BTreeMap<u32, Polynomial>,
    limits: &EliminationLimits,
) -> Result<Polynomial, EliminationError> {
    let leading = coefficient(linear, 1);
    let root_numerator = -coefficient(linear, 0);
    if root_numerator.is_zero() && !other.contains_key(&0) {
        return Ok(Polynomial::zero());
    }
    // Homogeneous sparse Horner evaluation of a^n f(-b/a) for ax + b.
    let (&degree, leading_term) = other.last_key_value().expect("nonzero polynomial");
    let mut result = leading_term.clone();
    let mut previous = degree;
    for (&power, term) in other.iter().rev().skip(1) {
        symrs_core::check_cancelled()?;
        let root_power = polynomial_power(root_numerator.clone(), previous - power, limits)?;
        let leading_power = polynomial_power(leading.clone(), degree - power, limits)?;
        result = checked_add(
            &checked_multiply(&result, &root_power, limits)?,
            &checked_multiply(term, &leading_power, limits)?,
            limits,
        )?;
        previous = power;
    }
    let root_power = polynomial_power(root_numerator, previous, limits)?;
    let result = checked_multiply(&result, &root_power, limits)?;
    Ok(result)
}

/// Computes the discriminant of polynomial with respect to the named variable.
///
/// For degree n >= 1, this uses the formula
/// (-1)^(n(n-1)/2) Res(f, f') / leading_coefficient(f), with an exact
/// division in the remaining parameter ring. A linear polynomial has
/// discriminant 1; zero and nonzero constants
/// have discriminant 0. The returned value is a sparse Q-polynomial in the
/// parameters, interpreted at the generic degree of the input. As with
/// resultants, specializing parameters so the degree drops and then recomputing
/// the lower-degree discriminant can give a different value.
///
/// [`EliminationLimits`] governs the derivative resultant and sparse intermediates.
///
/// # Errors
/// Returns EliminationError::ResourceLimit when a configured bound is
/// exceeded, or an exact arithmetic error if an internal sparse operation
/// cannot be represented.
pub fn discriminant(
    polynomial: &Polynomial,
    variable: &Symbol,
) -> Result<Polynomial, EliminationError> {
    discriminant_with_limits(polynomial, variable, &EliminationLimits::default())
}

/// Computes a discriminant using caller-supplied finite work limits.
pub fn discriminant_with_limits(
    polynomial: &Polynomial,
    variable: &Symbol,
    limits: &EliminationLimits,
) -> Result<Polynomial, EliminationError> {
    symrs_core::check_cancelled()?;
    check_input_terms(polynomial, limits)?;
    if polynomial.is_zero() {
        return Ok(Polynomial::zero());
    }
    let coefficients = split_variable(polynomial, variable)?;
    let Some(polynomial_degree) = degree(&coefficients) else {
        return Err(EliminationError::Invariant(
            "nonzero polynomial has no coefficient",
        ));
    };
    if polynomial_degree == 0 {
        return Ok(Polynomial::zero());
    }
    if polynomial_degree == 1 {
        return Ok(Polynomial::one());
    }

    let leading_coefficient = coefficient(&coefficients, polynomial_degree);
    let derivative = derivative(polynomial, variable)?;
    let resultant = resultant_with_limits(polynomial, &derivative, variable, limits)?;
    let quotient = exact_quotient(&resultant, &leading_coefficient)?;
    let discriminant = if polynomial_degree % 4 >= 2 {
        -quotient
    } else {
        quotient
    };
    check_intermediate_terms(&discriminant, limits)?;
    Ok(discriminant)
}

fn check_input_terms(
    polynomial: &Polynomial,
    limits: &EliminationLimits,
) -> Result<(), EliminationError> {
    if polynomial.term_count() > limits.max_input_terms {
        return Err(EliminationError::ResourceLimit {
            resource: EliminationResource::InputTerms,
            limit: limits.max_input_terms,
        });
    }
    Ok(())
}

fn check_intermediate_terms(
    polynomial: &Polynomial,
    limits: &EliminationLimits,
) -> Result<(), EliminationError> {
    if polynomial.term_count() > limits.max_intermediate_terms {
        return Err(EliminationError::ResourceLimit {
            resource: EliminationResource::IntermediateTerms,
            limit: limits.max_intermediate_terms,
        });
    }
    Ok(())
}

fn checked_add(
    left: &Polynomial,
    right: &Polynomial,
    limits: &EliminationLimits,
) -> Result<Polynomial, EliminationError> {
    if left
        .term_count()
        .checked_add(right.term_count())
        .is_none_or(|n| n > limits.max_intermediate_terms)
    {
        return Err(EliminationError::ResourceLimit {
            resource: EliminationResource::IntermediateTerms,
            limit: limits.max_intermediate_terms,
        });
    }
    let result = left + right;
    check_intermediate_terms(&result, limits)?;
    Ok(result)
}

fn checked_multiply(
    left: &Polynomial,
    right: &Polynomial,
    limits: &EliminationLimits,
) -> Result<Polynomial, EliminationError> {
    if left
        .term_count()
        .checked_mul(right.term_count())
        .is_none_or(|n| n > limits.max_intermediate_terms)
    {
        return Err(EliminationError::ResourceLimit {
            resource: EliminationResource::IntermediateTerms,
            limit: limits.max_intermediate_terms,
        });
    }
    let result = left.mul(right)?;
    check_intermediate_terms(&result, limits)?;
    Ok(result)
}

fn polynomial_power(
    base: Polynomial,
    exponent: u32,
    limits: &EliminationLimits,
) -> Result<Polynomial, EliminationError> {
    let mut exponent = exponent;
    let mut result = Polynomial::one();
    let mut power = base;
    while exponent > 0 {
        symrs_core::check_cancelled()?;
        if exponent & 1 == 1 {
            result = checked_multiply(&result, &power, limits)?;
        }
        exponent >>= 1;
        if exponent > 0 {
            power = checked_multiply(&power, &power, limits)?;
        }
    }
    Ok(result)
}

fn degree(coefficients: &BTreeMap<u32, Polynomial>) -> Option<u32> {
    coefficients.last_key_value().map(|(degree, _)| *degree)
}

fn coefficient(coefficients: &BTreeMap<u32, Polynomial>, degree: u32) -> Polynomial {
    coefficients
        .get(&degree)
        .cloned()
        .unwrap_or_else(Polynomial::zero)
}

fn sylvester_matrix(
    left: &BTreeMap<u32, Polynomial>,
    left_degree: u32,
    right: &BTreeMap<u32, Polynomial>,
    right_degree: u32,
) -> Result<DenseMatrix<Polynomial>, EliminationError> {
    let left_rows = usize::try_from(right_degree).map_err(|_| {
        EliminationError::Invariant("right degree does not fit the Sylvester matrix")
    })?;
    let right_rows = usize::try_from(left_degree).map_err(|_| {
        EliminationError::Invariant("left degree does not fit the Sylvester matrix")
    })?;
    let dimension = left_rows
        .checked_add(right_rows)
        .ok_or(EliminationError::Invariant(
            "Sylvester matrix dimension overflow",
        ))?;
    let allocation = || {
        EliminationError::Polynomial(PolynomialError::ResourceLimit(format!(
            "cannot allocate a {dimension} by {dimension} Sylvester matrix"
        )))
    };
    let cells = dimension.checked_mul(dimension).ok_or_else(allocation)?;
    std::alloc::Layout::array::<Polynomial>(cells)
        .ok()
        .filter(|layout| layout.size() <= crate::MAX_DENSE_WORKSPACE_BYTES)
        .ok_or_else(allocation)?;
    let mut entries = Vec::new();
    entries.try_reserve_exact(cells).map_err(|_| allocation())?;
    for (coefficients, degree, rows) in [
        (left, left_degree, left_rows),
        (right, right_degree, right_rows),
    ] {
        for offset in 0..rows {
            symrs_core::check_cancelled()?;
            let start = entries.len();
            entries.resize_with(start + dimension, Polynomial::zero);
            for (&power, coefficient) in coefficients {
                entries[start + offset + (degree - power) as usize] = coefficient.clone();
            }
        }
    }
    DenseMatrix::new(dimension, dimension, entries).map_err(|_| allocation())
}

// A work meter counts scalar operations, not the term growth within each one.
struct SylvesterRing<'a>(&'a EliminationLimits);

impl RingContext<Polynomial> for SylvesterRing<'_> {
    type Error = EliminationError;

    fn zero(&self) -> Polynomial {
        Polynomial::zero()
    }

    fn one(&self) -> Polynomial {
        Polynomial::one()
    }

    fn try_is_zero(&self, x: &Polynomial) -> Result<bool, Self::Error> {
        Ok(x.is_zero())
    }

    fn add(&self, x: &Polynomial, y: &Polynomial) -> Result<Polynomial, Self::Error> {
        checked_add(x, y, self.0)
    }

    fn sub(&self, x: &Polynomial, y: &Polynomial) -> Result<Polynomial, Self::Error> {
        checked_add(x, &-y, self.0)
    }

    fn mul(&self, x: &Polynomial, y: &Polynomial) -> Result<Polynomial, Self::Error> {
        checked_multiply(x, y, self.0)
    }

    fn neg(&self, x: &Polynomial) -> Result<Polynomial, Self::Error> {
        Ok(-x)
    }
}

impl ExactDivRing<Polynomial> for SylvesterRing<'_> {
    fn div_exact(&self, x: &Polynomial, y: &Polynomial) -> Result<Option<Polynomial>, Self::Error> {
        let quotient = CanonicalRing.div_exact(x, y)?;
        if let Some(value) = &quotient {
            check_intermediate_terms(value, self.0)?;
        }
        Ok(quotient)
    }
}

fn bareiss_determinant(
    matrix: &DenseMatrix<Polynomial>,
    limits: &EliminationLimits,
) -> Result<Polynomial, EliminationError> {
    fraction_free::determinant(&SylvesterRing(limits), matrix)
        .map_err(|error| match error {
            FieldError::Cancelled(e) => e.into(),
            FieldError::Arithmetic(e) => e,
            FieldError::NonUnit => EliminationError::Invariant("non-exact Bareiss division"),
            FieldError::Shape(e) => PolynomialError::ResourceLimit(e.to_string()).into(),
        })?
        .ok_or(EliminationError::Invariant(
            "determinant matrix is not square",
        ))
}

fn derivative(polynomial: &Polynomial, variable: &Symbol) -> Result<Polynomial, EliminationError> {
    let Some(variable_index) = polynomial
        .variables
        .iter()
        .position(|candidate| candidate == variable)
    else {
        return Ok(Polynomial::zero());
    };
    let mut terms = BTreeMap::new();
    for (monomial, coefficient) in &polynomial.terms {
        symrs_core::check_cancelled()?;
        let exponent = monomial.0[variable_index];
        if exponent == 0 {
            continue;
        }
        let mut exponents = monomial.0.to_vec();
        exponents[variable_index] -= 1;
        let scalar = coefficient * BigRational::from_integer(BigInt::from(exponent));
        terms.insert(Monomial(exponents.into_boxed_slice()), scalar);
    }
    Ok(Polynomial {
        variables: polynomial.variables.clone(),
        terms,
    })
}

fn compact_support(polynomial: Polynomial) -> Polynomial {
    if polynomial.is_zero() {
        return Polynomial::zero();
    }
    let used = (0..polynomial.variables.len())
        .filter(|index| {
            polynomial
                .terms
                .keys()
                .any(|monomial| monomial.0[*index] != 0)
        })
        .collect::<Vec<_>>();
    if used.len() == polynomial.variables.len() {
        return polynomial;
    }
    let variables = used
        .iter()
        .map(|index| polynomial.variables[*index].clone())
        .collect();
    let terms = polynomial
        .terms
        .into_iter()
        .map(|(monomial, coefficient)| {
            let exponents = used.iter().map(|index| monomial.0[*index]).collect();
            (Monomial(exponents), coefficient)
        })
        .collect();
    Polynomial { variables, terms }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use num_bigint::BigInt;
    use num_rational::BigRational;

    use super::{
        EliminationError, EliminationLimits, EliminationResource, bareiss_determinant,
        discriminant, discriminant_with_limits, resultant, resultant_with_limits,
    };
    use crate::linear::normal_forms::DenseMatrix;
    use crate::{Expr, Polynomial, Symbol};

    fn polynomial(expression: Expr) -> Polynomial {
        Polynomial::from_expr(&expression).expect("test expression is a plain Q-polynomial")
    }

    fn x_power(variable: &Symbol, exponent: u32) -> Expr {
        Expr::pow(Expr::symbol(variable.name()), exponent).expect("nonnegative symbol power")
    }

    fn rational_integer(value: i64) -> BigRational {
        BigRational::from_integer(BigInt::from(value))
    }
    #[test]
    fn default_elimination_handles_double_digit_sylvester_dimensions() {
        let x = Symbol::new("x");
        for degree in [9, 12, 16] {
            let binomial = |c| polynomial(Expr::add([x_power(&x, degree), Expr::integer(c)]));
            assert_eq!(
                resultant(&binomial(1), &binomial(3), &x).unwrap(),
                polynomial(Expr::integer(1_u64 << degree))
            );
            // All three degrees have an even number of pairs of roots.
            assert_eq!(
                discriminant(&binomial(1), &x).unwrap(),
                polynomial(Expr::integer(BigInt::from(degree).pow(degree)))
            );
        }
    }

    #[test]
    fn resultant_matches_exact_numeric_and_symbolic_examples() {
        let x = Symbol::new("x");
        let y = Expr::symbol("y");
        let left = polynomial(Expr::add([
            Expr::mul([Expr::integer(2), x_power(&x, 2)]),
            Expr::mul([Expr::integer(3), Expr::symbol("x")]),
            Expr::integer(1),
        ]));
        let right = polynomial(Expr::add([
            Expr::mul([Expr::integer(5), Expr::symbol("x")]),
            Expr::integer(7),
        ]));
        assert_eq!(
            resultant(&left, &right, &x).expect("resultant"),
            polynomial(Expr::integer(18))
        );

        let left = polynomial(Expr::add([x_power(&x, 2), y.clone()]));
        let right = polynomial(Expr::add([Expr::symbol("x"), y.clone()]));
        let y_symbol = Symbol::new("y");
        let expected = polynomial(Expr::add([x_power(&y_symbol, 2), Expr::symbol("y")]));
        assert_eq!(
            resultant(&left, &right, &x).expect("symbolic resultant"),
            expected
        );

        let left = polynomial(Expr::add([
            Expr::mul([Expr::integer(2), x_power(&x, 3)]),
            Expr::mul([
                Expr::add([Expr::symbol("y"), Expr::integer(-1)]),
                Expr::symbol("x"),
            ]),
            Expr::integer(1),
        ]));
        let right = polynomial(Expr::add([x_power(&x, 2), Expr::symbol("y")]));
        let expected = polynomial(Expr::add([
            x_power(&y_symbol, 3),
            Expr::mul([Expr::integer(2), x_power(&y_symbol, 2)]),
            Expr::symbol("y"),
            Expr::integer(1),
        ]));
        assert_eq!(
            resultant(&left, &right, &x).expect("nontrivial symbolic resultant"),
            expected
        );
    }

    #[test]
    fn resultant_detects_common_roots_over_tested_specializations() {
        let x = Symbol::new("x");
        let parameter = Symbol::new("a");
        let left = polynomial(Expr::add([x_power(&x, 2), Expr::symbol("a")]));
        let right = polynomial(Expr::add([Expr::symbol("x"), Expr::symbol("a")]));
        let result = resultant(&left, &right, &x).expect("symbolic resultant");
        let expected = polynomial(Expr::add([x_power(&parameter, 2), Expr::symbol("a")]));
        assert_eq!(result, expected);
        assert_eq!(
            result
                .evaluate(&HashMap::from([(parameter.clone(), BigInt::from(0))]))
                .expect("specialize a=0"),
            rational_integer(0)
        );
        assert_eq!(
            result
                .evaluate(&HashMap::from([(parameter.clone(), BigInt::from(1))]))
                .expect("specialize a=1"),
            rational_integer(2)
        );

        // At a=0 the pair is x^2 and x, which share the root 0; at a=1 the
        // pair is x^2+1 and x+1, which have no common root even over C.
        let common = polynomial(Expr::mul([
            Expr::add([Expr::symbol("x"), Expr::integer(-1)]),
            Expr::add([Expr::symbol("x"), Expr::integer(2)]),
        ]));
        let also_common = polynomial(Expr::mul([
            Expr::add([Expr::symbol("x"), Expr::integer(-1)]),
            Expr::add([x_power(&x, 2), Expr::integer(1)]),
        ]));
        assert!(
            resultant(&common, &also_common, &x)
                .expect("common factor resultant")
                .is_zero()
        );
        let coprime = polynomial(Expr::add([x_power(&x, 2), Expr::integer(1)]));
        let linear = polynomial(Expr::add([Expr::symbol("x"), Expr::integer(1)]));
        assert_eq!(
            resultant(&coprime, &linear, &x).expect("coprime resultant"),
            polynomial(Expr::integer(2))
        );
    }

    #[test]
    fn resultant_handles_zero_constants_and_generic_degree_drops() {
        let x = Symbol::new("x");
        let zero = Polynomial::zero();
        let one = Polynomial::one();
        let constant = polynomial(Expr::integer(3));
        let quadratic = polynomial(Expr::add([x_power(&x, 2), Expr::integer(1)]));
        assert!(
            resultant(&zero, &quadratic, &x)
                .expect("zero polynomial resultant")
                .is_zero()
        );
        assert!(
            resultant(&quadratic, &zero, &x)
                .expect("right-zero polynomial resultant")
                .is_zero()
        );
        assert!(
            resultant(&zero, &zero, &x)
                .expect("two-zero polynomial resultant")
                .is_zero()
        );
        assert_eq!(
            resultant(&constant, &quadratic, &x).expect("constant resultant"),
            polynomial(Expr::integer(9))
        );
        assert_eq!(
            resultant(&constant, &polynomial(Expr::integer(5)), &x)
                .expect("constant-constant resultant"),
            one
        );

        let parameter = Symbol::new("a");
        let generic_linear = polynomial(Expr::add([
            Expr::mul([Expr::symbol("a"), Expr::symbol("x")]),
            Expr::integer(1),
        ]));
        let x_minus_one = polynomial(Expr::add([Expr::symbol("x"), Expr::integer(-1)]));
        let generic_result =
            resultant(&generic_linear, &x_minus_one, &x).expect("generic degree-one resultant");
        assert_eq!(
            generic_result,
            polynomial(Expr::mul([
                Expr::integer(-1),
                Expr::add([Expr::symbol("a"), Expr::integer(1)]),
            ]))
        );
        assert_eq!(
            generic_result
                .evaluate(&HashMap::from([(parameter.clone(), BigInt::from(0))]))
                .expect("evaluate generic resultant at degree drop"),
            rational_integer(-1)
        );
        let x_polynomial = polynomial(Expr::symbol("x"));
        assert_eq!(
            resultant(&generic_linear, &x_polynomial, &x).expect("parameter cancellation"),
            polynomial(Expr::integer(-1))
        );
        assert_eq!(
            resultant(&polynomial(Expr::integer(1)), &x_minus_one, &x)
                .expect("resultant after degree drop"),
            one
        );

        // Both leading coefficients vanish at a=0, so the generic resultant
        // specializes to 0 while recomputing after the drop gives 1.
        let first = generic_linear;
        let second = polynomial(Expr::add([
            Expr::mul([Expr::symbol("a"), Expr::symbol("x")]),
            Expr::integer(2),
        ]));
        assert_eq!(
            resultant(&first, &second, &x).expect("generic resultant"),
            polynomial(Expr::symbol("a"))
        );
    }

    #[test]
    fn discriminant_matches_exact_conventions_and_repeated_root_tests() {
        let x = Symbol::new("x");
        let a = Symbol::new("a");
        let b = Symbol::new("b");
        let c = Symbol::new("c");
        let quadratic = polynomial(Expr::add([
            Expr::mul([Expr::symbol("a"), x_power(&x, 2)]),
            Expr::mul([Expr::symbol("b"), Expr::symbol("x")]),
            Expr::symbol("c"),
        ]));
        let quadratic_discriminant = discriminant(&quadratic, &x).expect("quadratic discriminant");
        let expected_quadratic = polynomial(Expr::add([
            x_power(&b, 2),
            Expr::mul([Expr::integer(-4), Expr::symbol("a"), Expr::symbol("c")]),
        ]));
        assert_eq!(quadratic_discriminant, expected_quadratic);
        assert_eq!(
            quadratic_discriminant
                .evaluate(&HashMap::from([
                    (a.clone(), BigInt::from(0)),
                    (b.clone(), BigInt::from(3)),
                    (c.clone(), BigInt::from(5)),
                ]))
                .expect("specialize quadratic discriminant at degree drop"),
            rational_integer(9)
        );
        let specialized_linear = polynomial(Expr::add([
            Expr::mul([Expr::integer(3), Expr::symbol("x")]),
            Expr::integer(5),
        ]));
        assert_eq!(
            discriminant(&specialized_linear, &x).expect("discriminant after degree drop"),
            Polynomial::one()
        );

        let cubic = polynomial(Expr::add([
            Expr::mul([Expr::symbol("a"), x_power(&x, 3)]),
            Expr::mul([Expr::symbol("b"), Expr::symbol("x")]),
            Expr::symbol("c"),
        ]));
        let expected_cubic = polynomial(Expr::add([
            Expr::mul([Expr::integer(-4), Expr::symbol("a"), x_power(&b, 3)]),
            Expr::mul([Expr::integer(-27), x_power(&a, 2), x_power(&c, 2)]),
        ]));
        assert_eq!(
            discriminant(&cubic, &x).expect("cubic discriminant"),
            expected_cubic
        );

        let repeated = polynomial(Expr::add([
            x_power(&x, 3),
            Expr::mul([Expr::integer(-3), Expr::symbol("x")]),
            Expr::integer(2),
        ]));
        assert!(
            discriminant(&repeated, &x)
                .expect("repeated-root discriminant")
                .is_zero()
        );
        let simple = polynomial(Expr::add([x_power(&x, 3), Expr::integer(1)]));
        assert_eq!(
            discriminant(&simple, &x).expect("simple-root discriminant"),
            polynomial(Expr::integer(-27))
        );
        assert_eq!(
            discriminant(
                &polynomial(Expr::add([
                    Expr::mul([Expr::integer(3), Expr::symbol("x")]),
                    Expr::integer(2),
                ])),
                &x,
            )
            .expect("linear discriminant"),
            Polynomial::one()
        );
        assert!(
            discriminant(&polynomial(Expr::integer(5)), &x)
                .expect("constant discriminant")
                .is_zero()
        );
        assert!(
            discriminant(&Polynomial::zero(), &x)
                .expect("zero discriminant")
                .is_zero()
        );
    }

    #[test]
    fn linear_resultant_avoids_sylvester_and_preserves_degree_drop_and_sign() {
        let x = Symbol::new("x");
        let y = Expr::symbol("y");
        let z = Expr::symbol("z");
        let f = polynomial(Expr::add([
            x_power(&x, 16),
            Expr::mul([Expr::integer(-1), y.clone()]),
        ]));
        let g = polynomial(Expr::add([
            x_power(&x, 1),
            Expr::mul([Expr::integer(-1), z.clone()]),
        ]));
        let expected = polynomial(Expr::add([
            Expr::pow(z.clone(), 16).unwrap(),
            Expr::mul([Expr::integer(-1), y.clone()]),
        ]));
        assert_eq!(resultant(&f, &g, &x).unwrap(), expected);
        assert_eq!(resultant(&g, &f, &x).unwrap(), expected);

        let f = polynomial(Expr::add([x_power(&x, 3), z.clone()]));
        let h = polynomial(Expr::add([
            Expr::mul([y.clone(), x_power(&x, 1)]),
            z.clone(),
        ]));
        let expected = polynomial(Expr::add([
            Expr::mul([z.clone(), Expr::pow(y, 3).unwrap()]),
            Expr::mul([Expr::integer(-1), Expr::pow(z, 3).unwrap()]),
        ]));
        assert_eq!(resultant(&h, &f, &x).unwrap(), expected);
        assert_eq!(resultant(&f, &h, &x).unwrap(), -expected);
    }

    #[test]
    fn linear_resultant_handles_large_exact_powers() {
        let x = Symbol::new("x");
        let high_power = polynomial(x_power(&x, 100_000));
        let linear = polynomial(Expr::add([Expr::symbol("x"), Expr::integer(-2)]));
        let expected = polynomial(Expr::integer(BigInt::from(1) << 100_000usize));
        assert_eq!(resultant(&high_power, &linear, &x).unwrap(), expected);
    }

    #[test]
    fn unbounded_elimination_checks_storage_and_cancellation() {
        let x = Symbol::new("x");
        let huge = polynomial(x_power(&x, u32::MAX / 2));
        let limits = EliminationLimits::unbounded();
        assert!(matches!(
            resultant_with_limits(&huge, &huge, &x, &limits),
            Err(EliminationError::Polynomial(
                crate::PolynomialError::ResourceLimit(_)
            ))
        ));
        let timed = symrs_core::with_timeout(std::time::Duration::ZERO, || {
            resultant_with_limits(&huge, &huge, &x, &limits)
        });
        assert_eq!(
            timed,
            Err(EliminationError::Cancelled(symrs_core::Cancelled::timeout()))
        );
    }

    #[test]
    fn resource_limits_fail_explicitly_and_bareiss_pivots_exactly() {
        let x = Symbol::new("x");
        let quadratic = polynomial(Expr::add([x_power(&x, 2), Expr::integer(1)]));
        let linear = polynomial(Expr::add([Expr::symbol("x"), Expr::integer(1)]));
        let limits = EliminationLimits {
            max_sylvester_dimension: 2,
            ..EliminationLimits::default()
        };
        assert_eq!(
            resultant_with_limits(&quadratic, &quadratic, &x, &limits),
            Err(EliminationError::ResourceLimit {
                resource: EliminationResource::SylvesterDimension,
                limit: 2,
            })
        );

        let limits = EliminationLimits {
            max_input_terms: 1,
            ..EliminationLimits::default()
        };
        assert!(matches!(
            resultant_with_limits(&quadratic, &linear, &x, &limits),
            Err(EliminationError::ResourceLimit {
                resource: EliminationResource::InputTerms,
                limit: 1,
            })
        ));

        let limits = EliminationLimits {
            max_intermediate_terms: 0,
            ..EliminationLimits::default()
        };
        assert!(matches!(
            discriminant_with_limits(&quadratic, &x, &limits),
            Err(EliminationError::ResourceLimit {
                resource: EliminationResource::IntermediateTerms,
                limit: 0,
            })
        ));

        let matrix = DenseMatrix::from_fn(2, 2, |i, j| {
            if i == j {
                Polynomial::zero()
            } else {
                Polynomial::one()
            }
        })
        .unwrap();
        assert_eq!(
            bareiss_determinant(&matrix, &EliminationLimits::default()).expect("row pivot"),
            polynomial(Expr::integer(-1))
        );

        // Each product fits, but subtracting them exceeds the pre-cancellation budget.
        let matrix = DenseMatrix::from_fn(2, 2, |_, _| Polynomial::one()).unwrap();
        assert_eq!(
            bareiss_determinant(&matrix, &limits.with_max_intermediate_terms(1)),
            Err(EliminationError::ResourceLimit {
                resource: EliminationResource::IntermediateTerms,
                limit: 1,
            })
        );
    }
}
