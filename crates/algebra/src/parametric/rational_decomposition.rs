//! Partial-fraction decomposition and cross-representation equivalence.
//!
//! Yun supplies square-free components by default. Callers with an existing
//! factorization can supply finer blocks and retain their original scaling.

use thiserror::Error;

use super::parametric_polynomial::{ParametricPolynomial, ParametricPolynomialError};
use crate::{
    Expr, Polynomial, PolynomialConversionError, RationalFunction, RationalFunctionError,
    SquareFreeError, Symbol, UniPolynomial, square_free_factorization,
};

/// Dense degree budget for callers explicitly requesting bounded partial fractions.
pub const MAX_PARTIAL_FRACTION_DEGREE: usize = 16_384;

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
    /// Denominator base, monic for Yun components or as supplied by the caller.
    pub denominator: Expr,
    /// Positive power of the denominator base.
    pub multiplicity: u32,
}

/// Polynomial part and proper terms over the exact field Q(parameters).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ParametricPartialFractionDecomposition {
    /// Exact polynomial part in the selected variable.
    pub polynomial_part: Expr,
    /// Terms grouped by factor, then by increasing power.
    pub terms: Vec<ParametricPartialFractionTerm>,
}

/// Errors from exact partial fractions over Q(parameters).
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum ParametricRationalDecompositionError {
    /// The active cancellation token or deadline stopped this computation.
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    /// Dense conversion would exceed the configured degree limit.
    #[error("partial-fraction degree {degree} exceeds maximum {maximum}")]
    ResourceLimit { degree: usize, maximum: usize },
    /// Supplied factors do not form the denominator up to a nonzero scalar.
    #[error("invalid partial-fraction factors: {0}")]
    InvalidFactors(&'static str),
    /// The primary terms did not reconstruct the proper numerator.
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
    /// The active cancellation token or deadline stopped this computation.
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    /// The numerator or denominator contains a variable besides the selected one.
    #[error("input is not univariate in {0}")]
    NotUnivariate(String),
    /// Conversion to dense univariate coefficients failed.
    #[error("univariate conversion failed: {0:?}")]
    Conversion(PolynomialConversionError),
    /// The primary terms did not reconstruct the proper numerator.
    #[error("partial-fraction system has a nonzero remainder")]
    NonzeroRemainder,
    /// Dense conversion would exceed the explicit degree bound.
    #[error("partial-fraction degree {degree} exceeds maximum {maximum}")]
    ResourceLimit { degree: usize, maximum: usize },
    /// An exact square-free quotient or primary decomposition invariant failed.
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
/// together form the standard primary partial-fraction blocks.
///
/// # Errors
/// Returns an error for other variables, failed exact conversions/invariants,
/// or inputs whose denominator degree exceeds the resource bound.
pub fn partial_fraction_decomposition(
    rf: &RationalFunction,
    variable: &Symbol,
) -> Result<PartialFractionDecomposition, RationalDecompositionError> {
    partial_fraction_decomposition_with_max_degree(rf, variable, usize::MAX)
}

/// Computes exact partial fractions with an explicit dense input degree budget.
pub fn partial_fraction_decomposition_with_max_degree(
    rf: &RationalFunction,
    variable: &Symbol,
    max_degree: usize,
) -> Result<PartialFractionDecomposition, RationalDecompositionError> {
    symrs_core::check_cancelled()?;
    ensure_univariate(rf, variable)?;

    let numerator = UniPolynomial::from_polynomial(rf.numerator(), variable, max_degree)
        .map_err(map_conversion)?;
    let mut denominator = UniPolynomial::from_polynomial(rf.denominator(), variable, max_degree)
        .map_err(map_conversion)?;
    let denominator_degree = denominator
        .degree()
        .ok_or(RationalDecompositionError::Invariant("zero denominator"))?;
    let (polynomial_part, mut proper_numerator) = numerator
        .div_rem(&denominator)
        .ok_or(RationalDecompositionError::Invariant("zero denominator"))?;
    let factorization = square_free_factorization(rf.denominator(), variable)?;
    if denominator_degree == 0 || factorization.factors.is_empty() {
        return Ok(PartialFractionDecomposition {
            polynomial_part: polynomial_part.to_polynomial(variable),
            terms: Vec::new(),
        });
    }

    let mut factors = Vec::with_capacity(factorization.factors.len());
    for factor in factorization.factors {
        let base = UniPolynomial::from_polynomial(&factor.factor, variable, max_degree)
            .map_err(map_conversion)?;
        let degree = base.degree().ok_or(RationalDecompositionError::Invariant(
            "square-free factor is zero",
        ))?;
        factors.push((degree, factor, base));
    }
    factors.sort_by_key(|(degree, factor, _)| (*degree, factor.multiplicity));
    let mut terms = Vec::new();
    for (_, factor, base) in factors {
        for (multiplicity, numerator) in primary_numerators(
            &mut proper_numerator,
            &mut denominator,
            &base,
            factor.multiplicity,
        )? {
            terms.push(PartialFractionTerm {
                numerator: numerator.to_polynomial(variable),
                denominator: factor.factor.clone(),
                multiplicity,
            });
        }
    }
    if !proper_numerator.is_zero() {
        return Err(RationalDecompositionError::NonzeroRemainder);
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
/// irreducible-factor decomposition. For known factors use
/// [`partial_fraction_decomposition_parametric_with_factors`].
pub fn partial_fraction_decomposition_parametric(
    rf: &RationalFunction,
    variable: &Symbol,
) -> Result<ParametricPartialFractionDecomposition, ParametricRationalDecompositionError> {
    partial_fraction_decomposition_parametric_with_max_degree(rf, variable, usize::MAX)
}

/// Computes partial fractions over Q(parameters) with an explicit dense degree budget.
pub fn partial_fraction_decomposition_parametric_with_max_degree(
    rf: &RationalFunction,
    variable: &Symbol,
    max_degree: usize,
) -> Result<ParametricPartialFractionDecomposition, ParametricRationalDecompositionError> {
    symrs_core::check_cancelled()?;
    let numerator_sparse = rf.numerator();
    let denominator_sparse = rf.denominator();
    let numerator_degree = sparse_degree_in(numerator_sparse, variable);
    let denominator_degree = sparse_degree_in(denominator_sparse, variable);
    for degree in [numerator_degree, denominator_degree].into_iter().flatten() {
        if degree > max_degree {
            return Err(ParametricRationalDecompositionError::ResourceLimit {
                degree,
                maximum: max_degree,
            });
        }
    }
    let numerator = ParametricPolynomial::from_polynomial(numerator_sparse, variable)?;
    let denominator = ParametricPolynomial::from_polynomial(denominator_sparse, variable)?;
    let mut factors = denominator.square_free_factorization()?.factors;
    factors.sort_by_key(|f| (f.factor.degree(), f.multiplicity));
    partial_fraction_decomposition_parametric_with_factors(
        &numerator,
        &denominator,
        factors.into_iter().map(|f| (f.factor, f.multiplicity)),
    )
}

/// Decompose `numerator / denominator` using supplied primary blocks over
/// Q(parameters), without factoring again or merging equal multiplicities.
///
/// Bases are returned in input order and at their supplied scale, with increasing
/// powers per base. Parameter-only factors are units and need not be supplied.
/// The caller may supply irreducibles or coarser pairwise coprime bases; this
/// checks the factorization up to a unit, not irreducibility.
///
/// # Errors
/// Rejects a zero denominator, mismatched variables, zero factors or exponents,
/// overlapping or incomplete blocks, arithmetic failures, and cancellation.
pub fn partial_fraction_decomposition_parametric_with_factors(
    numerator: &ParametricPolynomial,
    denominator: &ParametricPolynomial,
    factors: impl IntoIterator<Item = (ParametricPolynomial, u32)>,
) -> Result<ParametricPartialFractionDecomposition, ParametricRationalDecompositionError> {
    use ParametricRationalDecompositionError::InvalidFactors;

    symrs_core::check_cancelled()?;
    let (polynomial_part, mut residual) = numerator.div_rem(denominator)?;
    let mut remaining = denominator.clone();
    let mut terms = Vec::new();
    for (base, multiplicity) in factors {
        symrs_core::check_cancelled()?;
        denominator.ensure_variable(&base)?;
        let Some(degree) = base.degree() else {
            return Err(InvalidFactors("zero base"));
        };
        if multiplicity == 0 {
            return Err(InvalidFactors("zero multiplicity"));
        }
        if degree == 0 {
            continue;
        }
        // Check before exponentiating even for a zero or improper numerator.
        if multiplicity as usize > remaining.degree().unwrap_or(0) / degree {
            return Err(InvalidFactors("block degree exceeds remaining denominator"));
        }
        let digits = primary_numerators(&mut residual, &mut remaining, &base, multiplicity)
            .map_err(|error| match error {
                ParametricPolynomialError::NonExactDivision => {
                    InvalidFactors("block is not a coprime exact divisor")
                }
                other => other.into(),
            })?;
        let denominator = base.to_expr()?;
        for (multiplicity, numerator) in digits {
            terms.push(ParametricPartialFractionTerm {
                numerator: numerator.to_expr()?,
                denominator: denominator.clone(),
                multiplicity,
            });
        }
    }
    if remaining.degree() != Some(0) {
        return Err(InvalidFactors("incomplete factorization"));
    }
    if !residual.is_zero() {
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

// CRT is shared, but each field owns its arithmetic and reduced inverse.
trait EuclideanPolynomial: Clone {
    type Error: From<symrs_core::Cancelled>;
    const NONZERO_REMAINDER: Self::Error;
    fn nonzero(&self) -> bool;
    fn divide(&self, divisor: &Self) -> Result<(Self, Self), Self::Error>;
    fn product(&self, other: &Self) -> Result<Self, Self::Error>;
    fn difference(&self, other: &Self) -> Result<Self, Self::Error>;
    fn reduced_inverse(&self, modulus: &Self) -> Result<Option<Self>, Self::Error>;

    fn quotient(&self, divisor: &Self) -> Result<Self, Self::Error> {
        let (q, r) = self.divide(divisor)?;
        if r.nonzero() {
            return Err(Self::NONZERO_REMAINDER);
        }
        Ok(q)
    }
}

impl EuclideanPolynomial for UniPolynomial {
    type Error = RationalDecompositionError;
    const NONZERO_REMAINDER: Self::Error = RationalDecompositionError::NonzeroRemainder;
    fn reduced_inverse(&self, modulus: &Self) -> Result<Option<Self>, Self::Error> {
        Ok(self.inverse_mod(modulus)?)
    }
    fn nonzero(&self) -> bool {
        !self.is_zero()
    }
    fn divide(&self, divisor: &Self) -> Result<(Self, Self), Self::Error> {
        self.div_rem(divisor)
            .ok_or(RationalDecompositionError::Invariant("zero divisor"))
    }
    fn product(&self, other: &Self) -> Result<Self, Self::Error> {
        Ok(self.mul(other))
    }
    fn difference(&self, other: &Self) -> Result<Self, Self::Error> {
        Ok(self.sub(other))
    }
}

impl EuclideanPolynomial for ParametricPolynomial {
    type Error = ParametricPolynomialError;
    const NONZERO_REMAINDER: Self::Error = ParametricPolynomialError::NonExactDivision;
    fn nonzero(&self) -> bool {
        !self.is_zero()
    }
    fn reduced_inverse(&self, modulus: &Self) -> Result<Option<Self>, Self::Error> {
        self.inverse_mod(modulus)
    }
    fn divide(&self, divisor: &Self) -> Result<(Self, Self), Self::Error> {
        self.div_rem(divisor)
    }
    fn product(&self, other: &Self) -> Result<Self, Self::Error> {
        self.mul(other)
    }
    fn difference(&self, other: &Self) -> Result<Self, Self::Error> {
        self.sub(other)
    }
}

fn primary_numerators<P: EuclideanPolynomial>(
    residual: &mut P,
    denominator: &mut P,
    base: &P,
    multiplicity: u32,
) -> Result<Vec<(u32, P)>, P::Error> {
    let mut block = base.clone();
    for bit in (0..multiplicity.ilog2()).rev() {
        symrs_core::check_cancelled()?;
        block = block.product(&block)?;
        if multiplicity & (1 << bit) != 0 {
            block = block.product(base)?;
        }
    }
    // Split R/(B*C) = N/B + ((R - N*C)/B)/C. Removing B from the
    // remaining denominator also certifies coverage and rejects duplicates.
    let cofactor = denominator.quotient(&block)?;
    let inverse = cofactor
        .reduced_inverse(&block)?
        .ok_or(P::NONZERO_REMAINDER)?;
    let (_, reduced) = residual.divide(&block)?;
    let (_, mut numerator) = reduced.product(&inverse)?.divide(&block)?;
    *residual = residual
        .difference(&cofactor.product(&numerator)?)?
        .quotient(&block)?;
    *denominator = cofactor;
    let mut terms = Vec::new();
    for exponent in (1..=multiplicity).rev() {
        if !numerator.nonzero() {
            break;
        }
        symrs_core::check_cancelled()?;
        let (q, digit) = numerator.divide(base)?;
        if digit.nonzero() {
            terms.push((exponent, digit));
        }
        numerator = q;
    }
    if numerator.nonzero() {
        return Err(P::NONZERO_REMAINDER);
    }
    terms.reverse();
    Ok(terms)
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
    fn default_degree_is_unbounded_but_explicit_budget_is_checked() {
        let (x, variable) = x();
        let large = Expr::pow(x, 16_385).unwrap();
        let input = rf(large.clone());
        let result = partial_fraction_decomposition_parametric(&input, &variable).unwrap();
        assert_eq!(result.polynomial_part, large);
        assert!(result.terms.is_empty());
        assert!(matches!(
            partial_fraction_decomposition_parametric_with_max_degree(&input, &variable, 16_384),
            Err(ParametricRationalDecompositionError::ResourceLimit {
                degree: 16_385,
                maximum: 16_384
            })
        ));
    }

    #[test]
    fn supplied_blocks_keep_equal_multiplicities_separate_and_preserve_units() {
        let (x, variable) = x();
        let poly = |expr| ParametricPolynomial::from_expr(&expr, &variable).unwrap();
        let a = Expr::symbol("a");
        let f = Expr::add([Expr::mul([Expr::integer(2), x.clone()]), Expr::integer(1)]);
        let g = Expr::add([x.clone(), Expr::integer(-1)]);
        let denominator = Expr::mul([
            a.clone(),
            Expr::pow(f.clone(), 2).unwrap(),
            Expr::pow(g.clone(), 2).unwrap(),
        ]);
        let numerator = Expr::add([denominator.clone(), Expr::integer(1)]);
        let parts = partial_fraction_decomposition_parametric_with_factors(
            &poly(numerator.clone()),
            &poly(denominator.clone()),
            [(poly(a), 1), (poly(f.clone()), 2), (poly(g.clone()), 2)],
        )
        .unwrap();
        assert_eq!(parts.polynomial_part, Expr::integer(1));
        assert_eq!(
            parts
                .terms
                .iter()
                .map(|term| (&term.denominator, term.multiplicity))
                .collect::<Vec<_>>(),
            vec![(&f, 1), (&f, 2), (&g, 1), (&g, 2)]
        );
        let fractions = parts.terms.into_iter().map(|term| {
            Expr::mul([
                term.numerator,
                Expr::pow(term.denominator, -i64::from(term.multiplicity)).unwrap(),
            ])
        });
        let rebuilt = Expr::add(std::iter::once(parts.polynomial_part).chain(fractions));
        assert_eq!(
            rf(rebuilt),
            rf(Expr::mul([numerator, Expr::pow(denominator, -1).unwrap()]))
        );
    }

    #[test]
    fn rejects_bad_blocks_even_when_no_proper_terms_would_be_emitted() {
        let (x, variable) = x();
        let f = ParametricPolynomial::indeterminate(variable.clone());
        let g =
            ParametricPolynomial::from_expr(&Expr::add([x, Expr::integer(1)]), &variable).unwrap();
        let denominator = f.mul(&g).unwrap();
        for factors in [
            vec![(f.clone(), 1)],
            vec![(f.clone(), 1), (f.clone(), 1)],
            vec![(f.clone(), 0)],
            vec![(f.clone(), u32::MAX)],
        ] {
            assert!(matches!(
                partial_fraction_decomposition_parametric_with_factors(
                    &denominator,
                    &denominator,
                    factors
                ),
                Err(ParametricRationalDecompositionError::InvalidFactors(_))
            ));
        }
        let square = f.mul(&f).unwrap();
        assert!(matches!(
            partial_fraction_decomposition_parametric_with_factors(
                &square,
                &square,
                [(f.clone(), 1), (f, 1)]
            ),
            Err(ParametricRationalDecompositionError::InvalidFactors(_))
        ));
    }

    #[test]
    fn parameterized_primary_blocks_reconstruct_and_honor_cancellation() {
        let (x, variable) = x();
        let a = Expr::symbol("a");
        let repeated = Expr::add([x.clone(), a]);
        let input = rf(Expr::mul([
            Expr::integer(3),
            Expr::pow(x, -1).unwrap(),
            Expr::pow(repeated, -2).unwrap(),
        ]));
        let parts = partial_fraction_decomposition_parametric_with_max_degree(
            &input,
            &variable,
            usize::MAX,
        )
        .unwrap();
        let rebuilt = Expr::add(parts.terms.into_iter().map(|term| {
            Expr::mul([
                term.numerator,
                Expr::pow(term.denominator, -i64::from(term.multiplicity)).unwrap(),
            ])
        }));
        assert_eq!(rf(rebuilt), input);
        let timed = symrs_core::with_timeout(std::time::Duration::ZERO, || {
            partial_fraction_decomposition_parametric(&input, &variable)
        });
        assert_eq!(
            timed,
            Err(ParametricRationalDecompositionError::Cancelled(
                symrs_core::Cancelled::timeout()
            ))
        );
    }

    #[test]
    fn extended_partial_fraction_degrees_and_exact_factor_order() {
        let (x, variable) = x();
        let reciprocal = |degree| {
            rf(Expr::pow(
                Expr::add([Expr::pow(x.clone(), degree).unwrap(), Expr::integer(1)]),
                -1,
            )
            .unwrap())
        };
        for degree in [65, 128, 256, 257, 1024] {
            let input = reciprocal(degree);
            let parts = partial_fraction_decomposition(&input, &variable).unwrap();
            assert_eq!(parts.terms.len(), 1);
            assert_eq!(rf(parts.to_expr_for_test()), input);
        }
        let too_large = reciprocal(257);
        assert!(matches!(
            partial_fraction_decomposition_with_max_degree(&too_large, &variable, 256),
            Err(RationalDecompositionError::ResourceLimit {
                degree: 257,
                maximum: 256
            })
        ));
        let square = Expr::pow(x.clone(), 2).unwrap();
        let input = rf(Expr::pow(
            Expr::mul([square.clone(), Expr::add([square, Expr::integer(1)])]),
            -1,
        )
        .unwrap());
        let parts = partial_fraction_decomposition(&input, &variable).unwrap();
        assert_eq!(parts.terms[0].denominator, p(x.clone()));
        assert_eq!(parts.terms[0].multiplicity, 2);
        assert_eq!(rf(parts.to_expr_for_test()), input);
        let parametric = partial_fraction_decomposition_parametric(&input, &variable).unwrap();
        assert_eq!(parametric.terms[0].denominator, x);
        assert_eq!(parametric.terms[0].multiplicity, 2);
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
