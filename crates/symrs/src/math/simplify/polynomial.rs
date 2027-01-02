//! Exact polynomial operations on expressions, retaining their domain conditions.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, TryReserveError};
use std::sync::OnceLock;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive};
use symrs_algebra::commutative::CommutativeAlgebraError;
use symrs_algebra::groebner::ParametricIdeal;
use symrs_algebra::ideal::groebner_basis_exprs_with_limits;
use symrs_algebra::polynomial::SmallInt;
use symrs_algebra::{
    CompactPoly, FiniteFieldError, FiniteFieldPolynomial, GroebnerBasisError, GroebnerLimits,
    MonomialOrder, Polynomial, PolynomialError, PrimeField, RationalFunction,
    RationalFunctionError, integer_gcd, integer_lcm, rational_function,
};
use symrs_core::{Cancelled, Expr, ExprError, ExprView, Symbol, check_cancelled, substitute};
use thiserror::Error;

use symrs_algebra::multivariate_factorization::{
    MultivariateFactorizationError, MultivariateFactorizationOutcome,
    MultivariateFactorizationResourceLimit, factor_multivariate_polynomial,
};
use symrs_algebra::{
    FactorizationError, FactorizationOutcome, FactorizationResourceLimit,
    factor_univariate_polynomial,
};

/// Why a rational polynomial expression could not be factored.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum FactorExprError {
    /// The expression could not be converted to a rational polynomial.
    #[error(transparent)]
    Polynomial(#[from] PolynomialError),
    /// The univariate factorization failed an exact arithmetic check.
    #[error(transparent)]
    Univariate(#[from] FactorizationError),
    /// The multivariate factorization failed an exact arithmetic check.
    #[error(transparent)]
    Multivariate(#[from] MultivariateFactorizationError),
    /// The univariate factorization exhausted its default work budget.
    #[error("univariate factorization exceeded the {0:?} limit")]
    UnivariateResource(FactorizationResourceLimit),
    /// The multivariate factorization exhausted its default work budget.
    #[error("multivariate factorization exceeded the {0:?} limit")]
    MultivariateResource(MultivariateFactorizationResourceLimit),
}

/// Failure to interpret or transform an expression in the selected polynomial ring.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum PolynomialExprError {
    #[error(transparent)]
    Cancelled(#[from] Cancelled),
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Polynomial(#[from] PolynomialError),
    #[error(transparent)]
    Factorization(FactorExprError),
    #[error("factorization resource limit: {0}")]
    FactorizationLimit(String),
    #[error(transparent)]
    Field(#[from] FiniteFieldError),
    #[error(transparent)]
    Groebner(#[from] GroebnerBasisError),
    #[error(transparent)]
    Commutative(#[from] CommutativeAlgebraError),
    #[error("factor expects a polynomial in {selected}, found variables {variables:?}")]
    WrongVariables {
        selected: String,
        variables: Vec<String>,
    },
    #[error("finite-field factorization requires a univariate polynomial in the selected variable")]
    NotUnivariate,
    #[error("dense finite-field coefficients exceed one GiB")]
    DenseSize,
    #[error(transparent)]
    Allocation(#[from] TryReserveError),
    #[error("collect requires nonnegative powers")]
    InvalidPower,
    #[error("division by zero polynomial")]
    ZeroDivisor,
    #[error("polynomial division is not exact")]
    NonExactDivision,
    #[error("duplicate declared variable {0}")]
    DuplicateVariable(String),
    #[error("expression contains variable {0} outside the declared ring")]
    OutsideRing(String),
}

impl From<FactorExprError> for PolynomialExprError {
    fn from(error: FactorExprError) -> Self {
        match error {
            FactorExprError::UnivariateResource(limit) => {
                Self::FactorizationLimit(format!("{limit:?}"))
            }
            FactorExprError::MultivariateResource(limit) => {
                Self::FactorizationLimit(format!("{limit:?}"))
            }
            other => Self::Factorization(other),
        }
    }
}

/// Monic polynomial GCD over the rationals, with the conditions of both inputs.
pub fn polynomial_gcd(left: &Expr, right: &Expr) -> Result<Expr, RationalFunctionError> {
    let a = Polynomial::from_expr(&left.without_conditions())?;
    let b = Polynomial::from_expr(&right.without_conditions())?;
    let result = rational_function::polynomial_gcd(&a, &b)?.to_expr();
    Ok(result.with_conditions(
        left.domain_conditions()
            .iter()
            .chain(right.domain_conditions())
            .cloned(),
    ))
}

/// Factor over Q, allowing a rational function and an optional selected variable.
pub fn factor(expression: &Expr, variable: Option<&Symbol>) -> Result<Expr, PolynomialExprError> {
    let plain = expression.without_conditions();
    let factored = match Polynomial::from_expr(&plain) {
        Ok(polynomial) => {
            check_factor_variables(polynomial.variables(), variable)?;
            factor_polynomial(&polynomial)?
        }
        Err(poly_error) => {
            let rational = RationalFunction::from_expr_algebraic(&plain).map_err(|_| poly_error)?;
            if variable.is_some() {
                let mut vars = rational.numerator().variables().to_vec();
                for symbol in rational.denominator().variables() {
                    check_cancelled()?;
                    if !vars.contains(symbol) {
                        vars.push(symbol.clone());
                    }
                }
                check_factor_variables(&vars, variable)?;
            }
            let num = factor_polynomial(rational.numerator())?;
            let den = factor_polynomial(rational.denominator())?;
            if den.as_rational().is_some_and(BigRational::is_one) {
                num
            } else {
                Expr::div(&num, &den)?
            }
        }
    };
    Ok(factored.with_conditions(expression.domain_conditions().iter().cloned()))
}

/// Factor a univariate polynomial modulo a prime, lifting each coefficient to a centered integer.
pub fn factor_mod_prime(
    expression: &Expr,
    variable: Option<&Symbol>,
    modulus: u64,
) -> Result<Expr, PolynomialExprError> {
    let field = PrimeField::new(modulus)?;
    let polynomial = Polynomial::from_expr(&expression.without_conditions())?;
    let inferred = match polynomial.variables() {
        [] => None,
        [symbol] if variable.is_none_or(|selected| selected == symbol) => Some(symbol),
        _ => return Err(PolynomialExprError::NotUnivariate),
    };
    let image = prime_field_image(&polynomial, field)?;
    let result = if image.is_zero() {
        Expr::integer(0)
    } else {
        let factorization = image.factor()?;
        let centered = |value: u64| {
            let value = if value > modulus / 2 {
                i128::from(value) - i128::from(modulus)
            } else {
                i128::from(value)
            };
            Expr::integer(value)
        };
        let mut factors = vec![centered(factorization.unit())];
        for (factor, multiplicity) in factorization.factors() {
            check_cancelled()?;
            let symbol = inferred.expect("nonconstant input has an indeterminate");
            let mut terms = Vec::new();
            for (power, &coefficient) in factor.coefficients().iter().enumerate() {
                check_cancelled()?;
                if coefficient == 0 {
                    continue;
                }
                let coefficient = centered(coefficient);
                terms.push(if power == 0 {
                    coefficient
                } else {
                    Expr::mul([coefficient, Expr::pow(Expr::symbol(symbol.name()), power)?])
                });
            }
            factors.push(Expr::pow(Expr::add(terms), *multiplicity)?);
        }
        Expr::mul(factors)
    };
    Ok(result.with_conditions(expression.domain_conditions().iter().cloned()))
}

/// Group terms by nonnegative integral powers of a symbol, without expanding other factors.
pub fn collect(expression: &Expr, variable: &Symbol) -> Result<Expr, PolynomialExprError> {
    let terms = match expression.view() {
        ExprView::Add(terms) => terms,
        _ => std::slice::from_ref(expression),
    };
    let mut groups = BTreeMap::<u32, Vec<Expr>>::new();
    for term in terms {
        check_cancelled()?;
        let (exponent, coefficient) = split_power(term, variable)?;
        groups.entry(exponent).or_default().push(coefficient);
    }
    let mut pieces = Vec::with_capacity(groups.len());
    for (exponent, coefficients) in groups {
        check_cancelled()?;
        let coefficient = Expr::add(coefficients);
        pieces.push(if exponent == 0 {
            coefficient
        } else {
            Expr::mul([
                coefficient,
                Expr::pow(Expr::symbol(variable.name()), exponent)?,
            ])
        });
    }
    Ok(Expr::add(pieces).with_conditions(expression.domain_conditions().iter().cloned()))
}

/// Compute a basis over Q or Q(parameters), respecting the declared variable precedence.
pub fn groebner(
    generators: &[Expr],
    variables: Option<&[Symbol]>,
    parameters: &[Symbol],
    order: MonomialOrder,
    limits: GroebnerLimits,
) -> Result<Vec<Expr>, PolynomialExprError> {
    if !parameters.is_empty() {
        return Ok(ParametricIdeal::basis_exprs(
            generators, variables, parameters, order, limits,
        )?);
    }
    let ring = variables.map(GroebnerVariableOrder::new).transpose()?;
    let mut renamed = Vec::with_capacity(generators.len());
    let mut inferred = std::collections::BTreeSet::new();
    for expression in generators {
        check_cancelled()?;
        let mapped = match &ring {
            Some(ring) => ring.rename_expr(expression)?,
            None => {
                for symbol in expression.free_symbols_iter() {
                    inferred.insert(symbol.clone());
                }
                expression.clone()
            }
        };
        renamed.push(mapped);
    }
    let ordered_vars: Vec<Symbol> = match &ring {
        Some(ring) => ring.canonical.clone(),
        None => inferred.into_iter().collect(),
    };
    let basis = groebner_basis_exprs_with_limits(&renamed, &ordered_vars, order, limits)?;
    basis
        .into_iter()
        .map(|expression| {
            check_cancelled()?;
            Ok(match &ring {
                Some(ring) => substitute(&expression, &ring.inverse)?,
                None => expression,
            })
        })
        .collect()
}

/// A polynomial over Q with a compact integer numerator and a positive least denominator.
/// Only active variables participate in equality; the sparse rational view is built on demand.
#[derive(Debug)]
pub struct ScaledPolynomial {
    compact: CompactPoly,
    denominator: BigInt,
    sparse: OnceLock<Polynomial>,
}

impl PartialEq for ScaledPolynomial {
    fn eq(&self, other: &Self) -> bool {
        self.denominator == other.denominator && self.compact == other.compact
    }
}

impl Eq for ScaledPolynomial {}

impl ScaledPolynomial {
    #[must_use]
    pub fn from_polynomial(polynomial: &Polynomial) -> Self {
        let (compact, denominator) = CompactPoly::from_polynomial(polynomial);
        Self::new(compact, denominator)
    }

    #[must_use]
    pub fn variables(&self) -> &[Symbol] {
        self.compact.variables()
    }

    #[must_use]
    pub fn term_count(&self) -> usize {
        self.compact.term_count()
    }

    #[must_use]
    pub fn to_expr(&self) -> Expr {
        self.compact.to_expr_scaled(&self.denominator)
    }

    /// Materialize only for consumers that require the sparse rational interface.
    #[must_use]
    pub fn as_polynomial(&self) -> &Polynomial {
        self.sparse.get_or_init(|| {
            let mut polynomial = self.compact.to_polynomial();
            if !self.denominator.is_one() {
                for coefficient in polynomial.terms.values_mut() {
                    *coefficient /= &self.denominator;
                }
            }
            polynomial
        })
    }

    /// Total degree or degree in one variable; zero has no degree.
    pub fn degree(&self, variable: Option<&Symbol>) -> Result<Option<u64>, Cancelled> {
        if self.compact.is_zero() {
            return Ok(None);
        }
        let index = match variable {
            Some(symbol) => match self.variables().iter().position(|v| v == symbol) {
                Some(index) => Some(index),
                None => return Ok(Some(0)),
            },
            None => None,
        };
        let mut degree = 0;
        for (monomial, _) in self.compact.terms() {
            check_cancelled()?;
            let power = match index {
                Some(i) => u64::from(monomial.exponent(i)),
                None => monomial.total_degree(),
            };
            degree = degree.max(power);
        }
        Ok(Some(degree))
    }

    #[must_use]
    pub fn coefficient(&self, variable: &Symbol, power: u32) -> Expr {
        match self.variables().iter().position(|v| v == variable) {
            Some(index) => self
                .compact
                .coefficient_in(index, power)
                .to_expr_scaled(&self.denominator),
            None if power == 0 => self.to_expr(),
            None => Expr::integer(0),
        }
    }

    pub fn derivative(&self, variable: &Symbol, order: usize) -> Result<Self, Cancelled> {
        let index = self
            .variables()
            .iter()
            .position(|v| v == variable)
            .unwrap_or(self.variables().len());
        let mut current = Cow::Borrowed(&self.compact);
        for _ in 0..order {
            check_cancelled()?;
            if current.is_zero() {
                break;
            }
            current = Cow::Owned(current.partial_derivative(index));
        }
        Ok(Self::reduced(
            current.into_owned(),
            self.denominator.clone(),
        ))
    }

    pub fn factor(&self) -> Result<Expr, PolynomialExprError> {
        Ok(factor_polynomial(self.as_polynomial())?)
    }

    /// The monic associate of the integer GCD, or zero when both inputs are zero.
    pub fn gcd(&self, other: &Self) -> Result<Self, PolynomialError> {
        let mut common = self.compact.gcd_zp64(&other.compact)?;
        let Some(leading) = common.leading_coefficient() else {
            return Ok(Self::new(common, BigInt::one()));
        };
        let denominator = leading.to_bigint();
        if denominator.is_negative() {
            common = common.neg();
        }
        Ok(Self::reduced(common, denominator.abs()))
    }

    /// Divide in Q[variables], rejecting a nonzero remainder.
    pub fn exact_quotient(&self, divisor: &Self) -> Result<Self, PolynomialExprError> {
        if divisor.compact.is_zero() {
            return Err(PolynomialExprError::ZeroDivisor);
        }
        // Gauss’s lemma: an exact quotient by the primitive divisor stays in Z.
        let content = divisor.compact.content();
        let primitive = divisor.compact.remove_content(&content);
        let mut quotient = self
            .compact
            .div_exact(&primitive)?
            .ok_or(PolynomialExprError::NonExactDivision)?;
        let scale = BigRational::new(
            divisor.denominator.clone(),
            &self.denominator * content.to_bigint(),
        );
        let (numerator, denominator) = scale.into_raw();
        if !numerator.is_one() {
            quotient = quotient.scale(&SmallInt::from(numerator));
        }
        Ok(Self::reduced(quotient, denominator))
    }

    #[must_use]
    pub fn add(&self, other: &Self) -> Self {
        self.combine(other, CompactPoly::add)
    }

    #[must_use]
    pub fn sub(&self, other: &Self) -> Self {
        self.combine(other, CompactPoly::sub)
    }

    #[must_use]
    pub fn neg(&self) -> Self {
        Self::new(self.compact.neg(), self.denominator.clone())
    }

    pub fn mul(&self, other: &Self) -> Result<Self, PolynomialError> {
        let product = self.compact.mul(&other.compact)?;
        Ok(Self::reduced(
            product,
            &self.denominator * &other.denominator,
        ))
    }

    fn new(compact: CompactPoly, denominator: BigInt) -> Self {
        debug_assert!(denominator.is_positive());
        Self {
            compact: compact.trim_unused_variables(),
            denominator,
            sparse: OnceLock::new(),
        }
    }

    fn reduced(mut compact: CompactPoly, mut denominator: BigInt) -> Self {
        if !denominator.is_one() {
            let common = integer_gcd(&compact.content().to_bigint(), &denominator);
            if !common.is_one() {
                denominator /= &common;
                compact = compact.remove_content(&SmallInt::from(common));
            }
        }
        Self::new(compact, denominator)
    }

    fn combine(
        &self,
        other: &Self,
        operation: fn(&CompactPoly, &CompactPoly) -> CompactPoly,
    ) -> Self {
        if self.denominator == other.denominator {
            return Self::reduced(
                operation(&self.compact, &other.compact),
                self.denominator.clone(),
            );
        }
        let denominator = integer_lcm(&self.denominator, &other.denominator);
        let scaled = |p: &Self| {
            p.compact
                .scale(&SmallInt::from(&denominator / &p.denominator))
        };
        Self::reduced(operation(&scaled(self), &scaled(other)), denominator)
    }
}

pub(crate) fn factor_polynomial(polynomial: &Polynomial) -> Result<Expr, FactorExprError> {
    match factor_univariate_polynomial(polynomial)? {
        FactorizationOutcome::Complete(result) => Ok(factor_product(
            result.unit(),
            result
                .factors()
                .iter()
                .map(|factor| (factor.polynomial(), factor.multiplicity())),
        )),
        FactorizationOutcome::Zero => Ok(Expr::integer(0)),
        FactorizationOutcome::ResourceExhausted(limit) => {
            Err(FactorExprError::UnivariateResource(limit))
        }
        FactorizationOutcome::Unsupported(_) => match factor_multivariate_polynomial(polynomial)? {
            MultivariateFactorizationOutcome::Complete(result) => Ok(factor_product(
                result.unit(),
                result
                    .factors()
                    .iter()
                    .map(|factor| (factor.polynomial(), factor.multiplicity())),
            )),
            MultivariateFactorizationOutcome::Zero => Ok(Expr::integer(0)),
            MultivariateFactorizationOutcome::ResourceExhausted(limit) => {
                Err(FactorExprError::MultivariateResource(limit))
            }
        },
    }
}

fn factor_product<'a>(
    unit: &BigRational,
    factors: impl Iterator<Item = (&'a Polynomial, u32)>,
) -> Expr {
    let powers = factors.map(|(factor, multiplicity)| {
        Expr::pow(factor.to_expr(), multiplicity).expect("factor multiplicities are positive")
    });
    Expr::mul(std::iter::once(Expr::from_normalized_rational(unit.clone())).chain(powers))
}

fn check_factor_variables(
    variables: &[Symbol],
    selected: Option<&Symbol>,
) -> Result<(), PolynomialExprError> {
    if let Some(variable) = selected
        && variables.iter().any(|candidate| candidate != variable)
    {
        return Err(PolynomialExprError::WrongVariables {
            selected: variable.name().to_owned(),
            variables: variables
                .iter()
                .map(|symbol| symbol.name().to_owned())
                .collect(),
        });
    }
    Ok(())
}

fn prime_field_image(
    polynomial: &Polynomial,
    field: PrimeField,
) -> Result<FiniteFieldPolynomial, PolynomialExprError> {
    let residue = |n: &BigInt| {
        let value = (n.magnitude() % field.characteristic())
            .to_u64()
            .expect("residue is smaller than the u64 modulus");
        if n.is_negative() {
            field.negate(value)
        } else {
            value
        }
    };
    let mut coefficients = Vec::new();
    for (powers, coefficient) in polynomial.terms() {
        check_cancelled()?;
        let value = field.divide(residue(coefficient.numer()), residue(coefficient.denom()))?;
        if value == 0 {
            continue;
        }
        let power = usize::try_from(powers.first().copied().unwrap_or_default())
            .map_err(|_| PolynomialExprError::DenseSize)?;
        if coefficients.len() <= power {
            let len = power
                .checked_add(1)
                .filter(|&n| n <= (1 << 30) / size_of::<u64>())
                .ok_or(PolynomialExprError::DenseSize)?;
            coefficients.try_reserve(len - coefficients.len())?;
            coefficients.resize(len, 0);
        }
        coefficients[power] = value;
    }
    Ok(FiniteFieldPolynomial::from_coefficients(
        field,
        &coefficients,
    )?)
}

fn split_power(term: &Expr, variable: &Symbol) -> Result<(u32, Expr), PolynomialExprError> {
    let factors = match term.view() {
        ExprView::Mul(factors) => factors,
        _ => std::slice::from_ref(term),
    };
    let mut exponent = 0u32;
    let mut rest = Vec::with_capacity(factors.len());
    for factor in factors {
        check_cancelled()?;
        let power = match factor.view() {
            ExprView::Symbol(symbol) if symbol == variable => 1,
            ExprView::Pow { base, exponent } if base.as_symbol() == Some(variable) => {
                exponent.to_u32().ok_or(PolynomialExprError::InvalidPower)?
            }
            _ => {
                rest.push(factor.clone());
                continue;
            }
        };
        exponent = exponent
            .checked_add(power)
            .ok_or(PolynomialError::ExponentOverflow)?;
    }
    Ok((exponent, Expr::mul(rest)))
}

// The backend uses symbol-name order. A simultaneous permutation changes
// precedence without introducing synthetic variables or changing the ring.
struct GroebnerVariableOrder {
    canonical: Vec<Symbol>,
    forward: HashMap<Expr, Expr>,
    inverse: HashMap<Expr, Expr>,
}

impl GroebnerVariableOrder {
    fn new(declared: &[Symbol]) -> Result<Self, PolynomialExprError> {
        let mut canonical = declared.to_vec();
        canonical.sort_unstable();
        if let Some(duplicate) = canonical.windows(2).find(|pair| pair[0] == pair[1]) {
            return Err(PolynomialExprError::DuplicateVariable(
                duplicate[0].name().to_owned(),
            ));
        }
        let mut forward = HashMap::new();
        let mut inverse = HashMap::new();
        for (original, renamed) in declared.iter().zip(&canonical) {
            check_cancelled()?;
            let original = Expr::from(original);
            let renamed = Expr::from(renamed);
            forward.insert(original.clone(), renamed.clone());
            inverse.insert(renamed, original);
        }
        Ok(Self {
            canonical,
            forward,
            inverse,
        })
    }

    fn rename_expr(&self, expression: &Expr) -> Result<Expr, PolynomialExprError> {
        for symbol in expression.free_symbols_iter() {
            if self.canonical.binary_search(symbol).is_err() {
                return Err(PolynomialExprError::OutsideRing(symbol.name().to_owned()));
            }
        }
        Ok(substitute(expression, &self.forward)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scaled(expression: &Expr) -> Result<ScaledPolynomial, PolynomialError> {
        Ok(ScaledPolynomial::from_polynomial(&Polynomial::from_expr(
            expression,
        )?))
    }

    #[test]
    fn dense_rational_arithmetic_stays_compact_through_chained_operations()
    -> Result<(), PolynomialExprError> {
        let symbol = Symbol::new("x");
        let x = Expr::symbol("x");
        let linear = Expr::add([Expr::mul([Expr::integer(2), x.clone()]), Expr::integer(1)]);
        let divisor = scaled(&Expr::mul([Expr::rational(-3, 5).unwrap(), linear]))?;
        for size in [256, 2048, 8192] {
            let powers = (1..size).map(|k| Expr::pow(x.clone(), k).unwrap());
            let terms = Expr::add(std::iter::once(Expr::integer(1)).chain(powers));
            let a = scaled(&Expr::mul([Expr::rational(1, 7).unwrap(), terms]))?;
            let product = a.mul(&divisor)?;
            let sum = product.add(&a);
            let restored = sum.sub(&a);
            let q = restored.exact_quotient(&divisor)?;
            let negative = q.neg();
            let derivative = negative.derivative(&symbol, 1)?;
            let common = product.gcd(&divisor)?;
            assert_eq!(
                common.to_expr(),
                Expr::add([x.clone(), Expr::rational(1, 2).unwrap()])
            );
            assert_eq!(
                derivative.coefficient(&symbol, 0),
                Expr::rational(-1, 7).unwrap()
            );
            assert_eq!(derivative.term_count(), size - 1);
            assert_eq!(q.compact, a.compact);
            assert_eq!(q.denominator, a.denominator);
            for p in [
                &a,
                &divisor,
                &product,
                &sum,
                &restored,
                &q,
                &negative,
                &derivative,
                &common,
            ] {
                assert!(p.sparse.get().is_none());
            }
        }
        Ok(())
    }

    #[test]
    fn multivariate_factor_reports_exhausted_input_budget() {
        let limits = symrs_algebra::factorization::multivariate_factorization::MultivariateFactorizationLimits::default();
        let expression =
            Expr::mul((0..=limits.max_variable_slots).map(|i| Expr::symbol(format!("x{i}"))));
        let error = factor(&expression, None).expect_err("oversize input cannot be certified");
        assert!(error.to_string().contains("factorization resource limit"));
    }

    #[test]
    fn polynomial_gcd_with_zero_is_monic_in_either_order() {
        let zero = Expr::integer(0);
        let x = Expr::symbol("x");
        let polynomial = Expr::add([Expr::mul([Expr::integer(-2), x.clone()]), Expr::integer(3)]);
        let monic = Expr::add([x.clone(), Expr::rational(-3, 2).unwrap()]);
        assert_eq!(polynomial_gcd(&zero, &x).unwrap(), x);
        assert_eq!(polynomial_gcd(&x, &zero).unwrap(), x);
        assert_eq!(polynomial_gcd(&zero, &polynomial).unwrap(), monic);
        assert_eq!(polynomial_gcd(&polynomial, &zero).unwrap(), monic);
        assert_eq!(polynomial_gcd(&zero, &zero).unwrap(), zero);
        assert_eq!(
            polynomial_gcd(&zero, &Expr::integer(3)).unwrap(),
            Expr::integer(1)
        );
    }

    fn polynomial_quotient(dividend: &Expr, divisor: &Expr) -> Result<Expr, PolynomialExprError> {
        Ok(scaled(dividend)?
            .exact_quotient(&scaled(divisor)?)?
            .to_expr())
    }

    #[test]
    fn polynomial_quotient_preserves_rational_scaling() {
        let x = Expr::symbol("x");
        let half = Expr::rational(1, 2).unwrap();
        let dividend = Expr::add([
            Expr::pow(x.clone(), 2).unwrap(),
            Expr::rational(-1, 4).unwrap(),
        ]);
        let divisor = Expr::add([x.clone(), Expr::rational(-1, 2).unwrap()]);
        assert_eq!(
            polynomial_quotient(&dividend, &divisor).unwrap(),
            Expr::add([x.clone(), half]),
        );

        let twice_x = Expr::mul([Expr::integer(2), x.clone()]);
        assert_eq!(
            polynomial_quotient(&twice_x, &Expr::integer(3)).unwrap(),
            Expr::mul([Expr::rational(2, 3).unwrap(), x]),
        );
    }

    #[test]
    fn polynomial_quotient_rejects_zero_divisor_and_nonzero_remainder() {
        let x = Expr::symbol("x");
        assert!(polynomial_quotient(&x, &Expr::integer(0)).is_err());
        assert!(polynomial_quotient(&x, &Expr::add([x.clone(), Expr::integer(1)])).is_err());
    }

    #[test]
    fn modular_factorization_uses_centered_coefficients_and_checks_its_ring() {
        let x = Expr::symbol("x");
        let square = Expr::pow(x.clone(), 2).unwrap();
        let input = Expr::add([Expr::pow(x.clone(), 4).unwrap(), Expr::integer(1)]);
        let expected = Expr::mul([
            Expr::add([square.clone(), x.clone(), Expr::integer(-1)]),
            Expr::add([square, Expr::mul([Expr::integer(-1), x]), Expr::integer(-1)]),
        ]);
        assert_eq!(factor_mod_prime(&input, None, 3).unwrap(), expected);
        let hole = crate::DomainCondition::NonZero(Expr::symbol("x"));
        let partial = input.with_domain_condition(hole.clone());
        assert_eq!(
            factor_mod_prime(&partial, None, 3).unwrap(),
            expected.with_domain_condition(hole),
        );
        let dropped = Expr::add([
            input.clone(),
            Expr::mul([Expr::integer(3), Expr::pow(Expr::symbol("x"), 257).unwrap()]),
        ]);
        assert_eq!(factor_mod_prime(&dropped, None, 3).unwrap(), expected);
        assert!(factor_mod_prime(&input, None, 4).is_err());
        assert!(factor_mod_prime(&input, Some(&Symbol::new("y")), 3).is_err());
        assert!(factor_mod_prime(&Expr::rational(1, 3).unwrap(), None, 3).is_err());
    }

    #[test]
    fn collection_preserves_guards_and_rejects_negative_powers() {
        let variable = Symbol::new("x");
        let x = Expr::from(&variable);
        let y = Expr::symbol("y");
        let hole = crate::DomainCondition::NonZero(y.clone());
        let input = Expr::add([x.clone(), Expr::mul([x.clone(), y.clone()])])
            .with_domain_condition(hole.clone());
        let expected =
            Expr::mul([x.clone(), Expr::add([Expr::integer(1), y])]).with_domain_condition(hole);
        assert_eq!(collect(&input, &variable).unwrap(), expected);
        assert!(matches!(
            collect(&Expr::pow(x, -1).unwrap(), &variable),
            Err(PolynomialExprError::InvalidPower)
        ));
    }

    #[test]
    fn groebner_respects_declared_precedence_and_rejects_undeclared_symbols() {
        let variables = [Symbol::new("y"), Symbol::new("x")];
        let y = Expr::from(&variables[0]);
        let x = Expr::from(&variables[1]);
        let generators = [
            Expr::add([x.clone(), Expr::mul([Expr::integer(-1), y.clone()])]),
            Expr::add([Expr::pow(y.clone(), 2).unwrap(), Expr::integer(-1)]),
        ];
        let basis = |vars: &[Symbol]| {
            groebner(
                &generators,
                Some(vars),
                &[],
                MonomialOrder::Lex,
                GroebnerLimits::default(),
            )
        };
        let output = basis(&variables).unwrap();
        assert_eq!(output.len(), 2);
        assert!(output.contains(&Expr::add([y, Expr::mul([Expr::integer(-1), x.clone()])])));
        assert!(output.contains(&Expr::add([Expr::pow(x, 2).unwrap(), Expr::integer(-1)])));
        assert!(matches!(
            basis(&variables[..1]),
            Err(PolynomialExprError::OutsideRing(_))
        ));
    }
}
