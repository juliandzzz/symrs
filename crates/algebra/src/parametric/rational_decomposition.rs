//! Partial-fraction decomposition and cross-representation equivalence.
//!
//! Denominator factors are the monic square-free components supplied by Yun's
//! algorithm; they are not claimed irreducible over Q. All computations use
//! exact rational coefficients.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero;
use thiserror::Error;

use crate::parametric_polynomial::{ParametricPolynomial, ParametricPolynomialError};
use crate::{
    Expr, Polynomial, PolynomialConversionError, RationalFunction, RationalFunctionError,
    SquareFreeError, Symbol, UniPolynomial, square_free_factorization,
};

/// Maximum degree accepted for dense exact partial-fraction elimination.
pub const MAX_PARTIAL_FRACTION_DEGREE: usize = 64;

/// One proper numerator over a square-free factor raised to its multiplicity.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PartialFractionTerm {
    /// Polynomial numerator, of degree strictly less than the base factor.
    pub numerator: Polynomial,
    /// Monic square-free denominator base (not necessarily irreducible).
    pub denominator: Polynomial,
    /// Positive power of the denominator base.
    pub multiplicity: u32,
}

/// Polynomial part and deterministic list of proper partial-fraction terms.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PartialFractionDecomposition {
    /// Quotient in the polynomial division of the input numerator by denominator.
    pub polynomial_part: Polynomial,
    /// Nonzero terms ordered by increasing denominator degree, then multiplicity.
    pub terms: Vec<PartialFractionTerm>,
}

/// A proper partial-fraction term over Q(other symbols).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ParametricPartialFractionTerm {
    /// Exact numerator expression, of degree below the denominator base.
    pub numerator: Expr,
    /// Monic square-free polynomial base, not assumed irreducible.
    pub denominator: Expr,
    /// Positive power of the denominator base.
    pub multiplicity: u32,
}

/// Polynomial part and proper terms over the exact field Q(parameters).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ParametricPartialFractionDecomposition {
    /// Exact polynomial part in the selected variable.
    pub polynomial_part: Expr,
    /// Terms ordered by increasing factor degree and multiplicity.
    pub terms: Vec<ParametricPartialFractionTerm>,
}

/// Errors from exact partial fractions over Q(parameters).
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum ParametricRationalDecompositionError {
    /// Dense exact elimination would exceed the configured degree limit.
    #[error("partial-fraction degree {degree} exceeds maximum {maximum}")]
    ResourceLimit { degree: usize, maximum: usize },
    /// Exact elimination failed to reconstruct the proper numerator.
    #[error("parameterized partial-fraction system has a nonzero remainder")]
    NonzeroRemainder,
    /// A decomposition invariant failed.
    #[error("parameterized partial-fraction invariant failed: {0}")]
    Invariant(&'static str),
    /// Parameterized polynomial arithmetic failed.
    #[error(transparent)]
    Polynomial(#[from] ParametricPolynomialError),
    /// Rational-function coefficient arithmetic failed.
    #[error(transparent)]
    RationalFunction(#[from] RationalFunctionError),
    /// Expression construction failed while building exact coefficient values.
    #[error(transparent)]
    Expression(#[from] crate::ExprError),
}

/// Failures while decomposing or comparing exact rational functions.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum RationalDecompositionError {
    /// The numerator or denominator contains a variable besides the selected one.
    #[error("input is not univariate in {0}")]
    NotUnivariate(String),
    /// Conversion to dense univariate coefficients failed.
    #[error("univariate conversion failed: {0:?}")]
    Conversion(PolynomialConversionError),
    /// Exact linear elimination found an inconsistent reconstruction system.
    #[error("partial-fraction system has a nonzero remainder")]
    NonzeroRemainder,
    /// Dense elimination would exceed the explicit degree bound.
    #[error("partial-fraction degree {degree} exceeds maximum {maximum}")]
    ResourceLimit { degree: usize, maximum: usize },
    /// A supposedly exact square-free quotient or linear system invariant failed.
    #[error("partial-fraction invariant failed: {0}")]
    Invariant(&'static str),
    /// Rational-function expression conversion failed.
    #[error(transparent)]
    RationalFunction(#[from] RationalFunctionError),
    /// Square-free factorization failed.
    #[error(transparent)]
    SquareFree(#[from] SquareFreeError),
}

/// Computes an exact univariate partial-fraction decomposition over Q.
///
/// The square-free factor bases need not be irreducible; each factor's powers
/// together form the standard primary partial-fraction blocks. Dense Gaussian
/// elimination is bounded by MAX_PARTIAL_FRACTION_DEGREE.
///
/// # Errors
/// Returns an error for other variables, failed exact conversions/invariants,
/// or inputs whose denominator degree exceeds the resource bound.
pub fn partial_fraction_decomposition(
    rf: &RationalFunction,
    variable: &Symbol,
) -> Result<PartialFractionDecomposition, RationalDecompositionError> {
    for polynomial in [rf.numerator(), rf.denominator()] {
        if polynomial
            .variables()
            .iter()
            .any(|symbol| symbol != variable)
        {
            return Err(RationalDecompositionError::NotUnivariate(
                variable.name().to_owned(),
            ));
        }
    }

    let numerator =
        UniPolynomial::from_polynomial(rf.numerator(), variable, MAX_PARTIAL_FRACTION_DEGREE)
            .map_err(map_conversion)?;
    let denominator =
        UniPolynomial::from_polynomial(rf.denominator(), variable, MAX_PARTIAL_FRACTION_DEGREE)
            .map_err(map_conversion)?;
    let denominator_degree = denominator.degree().unwrap_or(0);
    if denominator_degree > MAX_PARTIAL_FRACTION_DEGREE {
        return Err(RationalDecompositionError::ResourceLimit {
            degree: denominator_degree,
            maximum: MAX_PARTIAL_FRACTION_DEGREE,
        });
    }
    let (polynomial_part, proper_numerator) = numerator
        .div_rem(&denominator)
        .ok_or(RationalDecompositionError::Invariant("zero denominator"))?;
    let factorization = square_free_factorization(rf.denominator(), variable)?;
    if denominator_degree == 0 || factorization.factors.is_empty() {
        return Ok(PartialFractionDecomposition {
            polynomial_part: polynomial_part.to_polynomial(variable),
            terms: Vec::new(),
        });
    }

    let mut factors = factorization.factors;
    factors.sort_by_key(|factor| {
        (
            UniPolynomial::from_polynomial(&factor.factor, variable, MAX_PARTIAL_FRACTION_DEGREE)
                .ok()
                .and_then(|p| p.degree())
                .unwrap_or(0),
            factor.multiplicity,
        )
    });
    let size = denominator_degree;
    let mut matrix = vec![vec![BigRational::zero(); size + 1]; size];
    let mut columns = Vec::with_capacity(size);
    for factor in &factors {
        let base =
            UniPolynomial::from_polynomial(&factor.factor, variable, MAX_PARTIAL_FRACTION_DEGREE)
                .map_err(map_conversion)?;
        let degree = base.degree().ok_or(RationalDecompositionError::Invariant(
            "square-free factor is zero",
        ))?;
        for multiplicity in 1..=factor.multiplicity {
            let mut power = UniPolynomial::one();
            for _ in 0..multiplicity {
                power = power.mul(&base);
            }
            let cofactor =
                denominator
                    .exact_quotient(&power)
                    .ok_or(RationalDecompositionError::Invariant(
                        "factor power does not divide denominator",
                    ))?;
            for numerator_degree in 0..degree {
                let column_poly = cofactor.mul(&UniPolynomial::monomial(
                    numerator_degree,
                    BigRational::from_integer(1.into()),
                ));
                let column = columns.len();
                columns.push((factor.factor.clone(), multiplicity, numerator_degree));
                for (row, row_values) in matrix.iter_mut().enumerate().take(size) {
                    row_values[column] = column_poly.coefficient(row);
                }
            }
        }
    }
    if columns.len() != size {
        return Err(RationalDecompositionError::Invariant(
            "unknown count differs from denominator degree",
        ));
    }
    for (row, row_values) in matrix.iter_mut().enumerate().take(size) {
        row_values[size] = proper_numerator.coefficient(row);
    }
    solve_square_system(&mut matrix)?;

    let mut terms = Vec::new();
    let mut offset = 0;
    for factor in &factors {
        let base =
            UniPolynomial::from_polynomial(&factor.factor, variable, MAX_PARTIAL_FRACTION_DEGREE)
                .map_err(map_conversion)?;
        let degree = base.degree().unwrap_or(0);
        for multiplicity in 1..=factor.multiplicity {
            let term_numerator = UniPolynomial::from_coefficients(
                (0..degree).map(|degree| matrix[offset + degree][size].clone()),
            );
            if !term_numerator.is_zero() {
                terms.push(PartialFractionTerm {
                    numerator: term_numerator.to_polynomial(variable),
                    denominator: factor.factor.clone(),
                    multiplicity,
                });
            }
            offset += degree;
        }
    }
    Ok(PartialFractionDecomposition {
        polynomial_part: polynomial_part.to_polynomial(variable),
        terms,
    })
}

/// Computes exact partial fractions over Q(parameters), treating all symbols
/// other than variable as algebraically independent coefficient parameters.
///
/// Terms use Yun's pairwise-coprime square-free multiplicity components. A
/// component is not necessarily irreducible, so this routine does not claim an
/// irreducible-factor decomposition. The dense exact linear system is bounded
/// by MAX_PARTIAL_FRACTION_DEGREE.
pub fn partial_fraction_decomposition_parametric(
    rf: &RationalFunction,
    variable: &Symbol,
) -> Result<ParametricPartialFractionDecomposition, ParametricRationalDecompositionError> {
    let numerator_sparse = rf.numerator();
    let denominator_sparse = rf.denominator();
    let numerator_degree = sparse_degree_in(numerator_sparse, variable);
    let denominator_degree = sparse_degree_in(denominator_sparse, variable);
    for degree in [numerator_degree, denominator_degree].into_iter().flatten() {
        if degree > MAX_PARTIAL_FRACTION_DEGREE {
            return Err(ParametricRationalDecompositionError::ResourceLimit {
                degree,
                maximum: MAX_PARTIAL_FRACTION_DEGREE,
            });
        }
    }
    let numerator_expression = numerator_sparse.to_expr();
    let denominator_expression = denominator_sparse.to_expr();
    let numerator =
        ParametricPolynomial::from_expr(&numerator_expression, variable).map_err(|_| {
            ParametricRationalDecompositionError::Invariant("input numerator conversion")
        })?;
    let denominator =
        ParametricPolynomial::from_expr(&denominator_expression, variable).map_err(|_| {
            ParametricRationalDecompositionError::Invariant("input denominator conversion")
        })?;
    let (polynomial_part, proper_numerator) = numerator.div_rem(&denominator)?;
    let denominator_degree = denominator.degree().unwrap_or(0);
    let factorization = denominator.square_free_factorization()?;
    if denominator_degree == 0 || factorization.factors.is_empty() {
        return Ok(ParametricPartialFractionDecomposition {
            polynomial_part: polynomial_part.to_expr()?,
            terms: Vec::new(),
        });
    }

    let mut factors = factorization.factors;
    factors.sort_by_key(|factor| (factor.factor.degree().unwrap_or(0), factor.multiplicity));
    let size = denominator_degree;
    let mut matrix = vec![vec![RationalFunction::zero(); size + 1]; size];
    let mut columns = Vec::with_capacity(size);
    let mut column_polynomials = Vec::with_capacity(size);
    for factor in &factors {
        let base = &factor.factor;
        let degree = base
            .degree()
            .ok_or(ParametricRationalDecompositionError::Invariant(
                "square-free factor is zero",
            ))?;
        for multiplicity in 1..=factor.multiplicity {
            let mut power = ParametricPolynomial::one(variable.clone());
            for _ in 0..multiplicity {
                power = power.mul(base).map_err(|_| {
                    ParametricRationalDecompositionError::Invariant("factor power multiplication")
                })?;
            }
            let cofactor = denominator.exact_quotient(&power).map_err(|_| {
                ParametricRationalDecompositionError::Invariant("factor power quotient")
            })?;
            for numerator_degree in 0..degree {
                let basis = parametric_monomial(variable, numerator_degree).map_err(|_| {
                    ParametricRationalDecompositionError::Invariant("monomial construction")
                })?;
                let column_polynomial = cofactor.mul(&basis).map_err(|_| {
                    ParametricRationalDecompositionError::Invariant("cofactor multiplication")
                })?;
                let column = columns.len();
                columns.push((factor.factor.clone(), multiplicity, numerator_degree));
                for (row, row_values) in matrix.iter_mut().enumerate().take(size) {
                    row_values[column] = column_polynomial.coefficient(row);
                }
                column_polynomials.push(column_polynomial);
            }
        }
    }
    if columns.len() != size {
        return Err(ParametricRationalDecompositionError::Invariant(
            "unknown count differs from denominator degree",
        ));
    }
    for (row, row_values) in matrix.iter_mut().enumerate().take(size) {
        row_values[size] = proper_numerator.coefficient(row);
    }
    solve_parametric_square_system(&mut matrix)?;

    let mut reconstructed = ParametricPolynomial::zero(variable.clone());
    let mut terms = Vec::new();
    let mut offset = 0;
    for factor in &factors {
        let degree = factor.factor.degree().unwrap_or(0);
        for multiplicity in 1..=factor.multiplicity {
            let coefficients = (0..degree)
                .map(|degree| matrix[offset + degree][size].clone())
                .collect::<Vec<_>>();
            let numerator_expression = coefficients_to_expression(variable, &coefficients)?;
            let numerator_polynomial =
                ParametricPolynomial::from_expr(&numerator_expression, variable).map_err(|_| {
                    ParametricRationalDecompositionError::Invariant("term numerator conversion")
                })?;
            if !numerator_polynomial.is_zero() {
                terms.push(ParametricPartialFractionTerm {
                    numerator: numerator_polynomial.to_expr()?,
                    denominator: factor.factor.to_expr()?,
                    multiplicity,
                });
            }
            for degree_index in 0..degree {
                let solution = matrix[offset + degree_index][size].clone();
                if solution.is_zero() {
                    continue;
                }
                let scalar = ParametricPolynomial::constant(variable.clone(), solution);
                let weighted = column_polynomials[offset + degree_index]
                    .mul(&scalar)
                    .map_err(|_| {
                        ParametricRationalDecompositionError::Invariant("solution weighting")
                    })?;
                reconstructed = reconstructed.add(&weighted).map_err(|_| {
                    ParametricRationalDecompositionError::Invariant("solution accumulation")
                })?;
            }
            offset += degree;
        }
    }
    if reconstructed != proper_numerator {
        return Err(ParametricRationalDecompositionError::NonzeroRemainder);
    }
    Ok(ParametricPartialFractionDecomposition {
        polynomial_part: polynomial_part.to_expr()?,
        terms,
    })
}

fn sparse_degree_in(polynomial: &Polynomial, variable: &Symbol) -> Option<usize> {
    let index = polynomial
        .variables()
        .iter()
        .position(|symbol| symbol == variable);
    polynomial
        .terms()
        .map(|(exponents, _)| index.map_or(0, |i| exponents[i] as usize))
        .max()
}

fn parametric_monomial(
    variable: &Symbol,
    degree: usize,
) -> Result<ParametricPolynomial, ParametricRationalDecompositionError> {
    if degree == 0 {
        return Ok(ParametricPolynomial::one(variable.clone()));
    }
    let expression = Expr::pow(Expr::symbol(variable.name()), BigInt::from(degree))?;
    Ok(ParametricPolynomial::from_expr(&expression, variable)?)
}

fn coefficients_to_expression(
    variable: &Symbol,
    coefficients: &[RationalFunction],
) -> Result<Expr, ParametricRationalDecompositionError> {
    let mut terms = Vec::with_capacity(coefficients.len());
    for (degree, coefficient) in coefficients.iter().enumerate() {
        if coefficient.is_zero() {
            continue;
        }
        let value = coefficient.to_expr()?;
        if degree == 0 {
            terms.push(value);
        } else {
            let power = Expr::pow(Expr::symbol(variable.name()), BigInt::from(degree))?;
            terms.push(Expr::mul([value, power]));
        }
    }
    Ok(Expr::add(terms))
}

fn solve_parametric_square_system(
    matrix: &mut [Vec<RationalFunction>],
) -> Result<(), ParametricRationalDecompositionError> {
    let size = matrix.len();
    for column in 0..size {
        let pivot = (column..size)
            .find(|&row| !matrix[row][column].is_zero())
            .ok_or(ParametricRationalDecompositionError::NonzeroRemainder)?;
        matrix.swap(column, pivot);
        let inverse = matrix[column][column].reciprocal()?;
        for value in matrix[column].iter_mut().skip(column) {
            *value = value.mul(&inverse)?;
        }
        let pivot_values = matrix[column].clone();
        for (row, row_values) in matrix.iter_mut().enumerate() {
            if row == column || row_values[column].is_zero() {
                continue;
            }
            let multiplier = row_values[column].clone();
            for (entry, value) in row_values.iter_mut().enumerate().skip(column) {
                *value = value.sub(&multiplier.mul(&pivot_values[entry])?)?;
            }
        }
    }
    Ok(())
}

/// Tests equality in the rational-function field over the common
/// nonzero-denominator domain. This does not assert equality of source poles or
/// preserve removable holes that canonical cancellation removes.
pub fn expressions_equivalent_as_rational_functions(
    left: &Expr,
    right: &Expr,
    variable: &Symbol,
) -> Result<bool, RationalDecompositionError> {
    let left = RationalFunction::from_expr_algebraic(left)?;
    let right = RationalFunction::from_expr_algebraic(right)?;
    ensure_univariate(&left, variable)?;
    ensure_univariate(&right, variable)?;
    Ok(left == right)
}

/// Tests whether an expression denotes the same rational-function field element
/// as rf, on the common nonzero-denominator domain (not pointwise pole data).
pub fn rational_function_matches_expr(
    rf: &RationalFunction,
    expr: &Expr,
    variable: &Symbol,
) -> Result<bool, RationalDecompositionError> {
    ensure_univariate(rf, variable)?;
    let expr = RationalFunction::from_expr_algebraic(expr)?;
    ensure_univariate(&expr, variable)?;
    Ok(rf == &expr)
}

fn ensure_univariate(
    rf: &RationalFunction,
    variable: &Symbol,
) -> Result<(), RationalDecompositionError> {
    if [rf.numerator(), rf.denominator()]
        .into_iter()
        .any(|polynomial| {
            polynomial
                .variables()
                .iter()
                .any(|symbol| symbol != variable)
        })
    {
        return Err(RationalDecompositionError::NotUnivariate(
            variable.name().to_owned(),
        ));
    }
    Ok(())
}

fn map_conversion(error: PolynomialConversionError) -> RationalDecompositionError {
    match error {
        PolynomialConversionError::DegreeLimit { degree, maximum } => {
            RationalDecompositionError::ResourceLimit { degree, maximum }
        }
        other => RationalDecompositionError::Conversion(other),
    }
}

fn solve_square_system(matrix: &mut [Vec<BigRational>]) -> Result<(), RationalDecompositionError> {
    let size = matrix.len();
    for column in 0..size {
        let pivot = (column..size)
            .find(|&row| !matrix[row][column].is_zero())
            .ok_or(RationalDecompositionError::NonzeroRemainder)?;
        matrix.swap(column, pivot);
        let divisor = matrix[column][column].clone();
        for value in matrix[column].iter_mut().skip(column) {
            *value /= &divisor;
        }
        let pivot_values = matrix[column].clone();
        for (row, row_values) in matrix.iter_mut().enumerate() {
            if row == column || row_values[column].is_zero() {
                continue;
            }
            let multiplier = row_values[column].clone();
            for (entry, value) in row_values.iter_mut().enumerate().skip(column) {
                *value -= &multiplier * &pivot_values[entry];
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn x() -> (Expr, Symbol) {
        (Expr::symbol("x"), Symbol::new("x"))
    }
    fn rf(expr: Expr) -> RationalFunction {
        RationalFunction::from_expr_algebraic(&expr).unwrap()
    }
    fn p(expr: Expr) -> Polynomial {
        Polynomial::from_expr(&expr).unwrap()
    }

    #[test]
    fn decomposition_covers_repeated_and_polynomial_parts() {
        let (x, symbol) = x();
        let x_minus_one = Expr::add([x.clone(), Expr::integer(-1)]);
        let input = rf(Expr::mul([
            Expr::add([Expr::pow(x.clone(), 2).unwrap(), Expr::integer(1)]),
            Expr::pow(
                Expr::mul([x.clone(), Expr::pow(x_minus_one.clone(), 2).unwrap()]),
                -1,
            )
            .unwrap(),
        ]));
        let decomposition = partial_fraction_decomposition(&input, &symbol).unwrap();
        assert_eq!(decomposition.terms.len(), 2);
        assert_eq!(rf(decomposition.to_expr_for_test()), input);

        let proper = rf(Expr::mul([
            Expr::add([Expr::pow(x.clone(), 3).unwrap(), Expr::integer(1)]),
            Expr::pow(
                Expr::add([Expr::pow(x.clone(), 2).unwrap(), Expr::integer(-1)]),
                -1,
            )
            .unwrap(),
        ]));
        let d = partial_fraction_decomposition(&proper, &symbol).unwrap();
        assert_eq!(d.polynomial_part, p(x.clone()));
        assert_eq!(rf(d.to_expr_for_test()), proper);

        let constant_part = rf(Expr::mul([
            Expr::pow(x.clone(), 2).unwrap(),
            Expr::pow(
                Expr::add([Expr::pow(x.clone(), 2).unwrap(), Expr::integer(-1)]),
                -1,
            )
            .unwrap(),
        ]));
        assert_eq!(
            partial_fraction_decomposition(&constant_part, &symbol)
                .unwrap()
                .polynomial_part,
            p(Expr::integer(1))
        );

        let canceled = rf(Expr::mul([
            Expr::add([Expr::pow(x.clone(), 2).unwrap(), Expr::integer(-1)]),
            Expr::pow(x_minus_one, -1).unwrap(),
        ]));
        let dc = partial_fraction_decomposition(&canceled, &symbol).unwrap();
        assert_eq!(
            dc.polynomial_part,
            p(Expr::add([x.clone(), Expr::integer(1)]))
        );
        assert!(dc.terms.is_empty());
    }

    #[test]
    fn equivalence_is_exact_and_rejects_other_variables_for_decomposition() {
        let (x, symbol) = x();
        let left = Expr::add([
            x.clone(),
            Expr::pow(Expr::add([x.clone(), Expr::integer(-1)]), -1).unwrap(),
        ]);
        let right = Expr::mul([
            Expr::add([
                Expr::pow(x.clone(), 2).unwrap(),
                Expr::mul([Expr::integer(-1), x.clone()]),
                Expr::integer(1),
            ]),
            Expr::pow(Expr::add([x.clone(), Expr::integer(-1)]), -1).unwrap(),
        ]);
        assert!(expressions_equivalent_as_rational_functions(&left, &right, &symbol).unwrap());
        let other = Expr::pow(Expr::add([x.clone(), Expr::integer(1)]), -1).unwrap();
        let one = Expr::pow(Expr::add([x.clone(), Expr::integer(-1)]), -1).unwrap();
        assert!(!expressions_equivalent_as_rational_functions(&one, &other, &symbol).unwrap());
        assert!(rational_function_matches_expr(&rf(left.clone()), &left, &symbol).unwrap());
        let multivariate = rf(Expr::add([x, Expr::symbol("y")]));
        assert!(matches!(
            partial_fraction_decomposition(&multivariate, &symbol),
            Err(RationalDecompositionError::NotUnivariate(_))
        ));
    }

    #[test]
    fn multiplicity_factor_bases_reconstruct_denominator() {
        let (x, symbol) = x();
        let denominator = Expr::mul([
            Expr::pow(Expr::add([x.clone(), Expr::integer(-1)]), 3).unwrap(),
            Expr::pow(Expr::add([x.clone(), Expr::integer(2)]), 2).unwrap(),
        ]);
        let input = rf(Expr::pow(denominator, -1).unwrap());
        let d = partial_fraction_decomposition(&input, &symbol).unwrap();
        assert_eq!(
            d.terms
                .iter()
                .map(|t| t.multiplicity)
                .collect::<std::collections::BTreeSet<_>>(),
            [1, 2, 3].into_iter().collect()
        );
        let factors = square_free_factorization(input.denominator(), &symbol).unwrap();
        let rebuilt = factors.factors.iter().fold(
            UniPolynomial::constant(factors.unit),
            |product, factor| {
                let base = UniPolynomial::from_polynomial(
                    &factor.factor,
                    &symbol,
                    MAX_PARTIAL_FRACTION_DEGREE,
                )
                .unwrap();
                (0..factor.multiplicity).fold(product, |value, _| value.mul(&base))
            },
        );
        assert_eq!(
            rebuilt,
            UniPolynomial::from_polynomial(
                input.denominator(),
                &symbol,
                MAX_PARTIAL_FRACTION_DEGREE
            )
            .unwrap()
        );
    }

    impl PartialFractionDecomposition {
        fn to_expr_for_test(&self) -> Expr {
            let fractions = self.terms.iter().map(|term| {
                Expr::mul([
                    term.numerator.to_expr(),
                    Expr::pow(term.denominator.to_expr(), -(term.multiplicity as i64)).unwrap(),
                ])
            });
            std::iter::once(self.polynomial_part.to_expr())
                .chain(fractions)
                .sum()
        }
    }
}
