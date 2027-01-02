use std::collections::BTreeMap;
use std::marker::PhantomData;

use num_rational::BigRational;
use symrs::math::hopf::HopfError;
use symrs::math::hopf::decorated::RotaBaxterTarget;
use symrs_algebra::linear::CanonicalRing;
use symrs_algebra::polynomial::{CancelOnly, LaurentError, SparseLaurent};
use symrs_algebra::series::{OrderedTermIter, SeriesError};
use symrs_algebra::{Polynomial, PolynomialError};
use symrs_core::{Expr, ExprError, Symbol};
use thiserror::Error;

/// Sparse finite exact Laurent polynomial in ε, with symbolic coefficients.
/// Terms absent from this value are exactly zero, not unknown asymptotic orders.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct MsLaurentSeries(SparseLaurent<i32, Expr>);

impl MsLaurentSeries {
    /// Expand coefficients, sum repeated powers, and remove zero coefficients.
    pub fn from_terms(terms: impl IntoIterator<Item = (i32, Expr)>) -> Result<Self, LaurentError> {
        SparseLaurent::from_expanded_terms(terms).map(Self)
    }

    pub fn terms(&self) -> impl ExactSizeIterator<Item = (i32, &Expr)> {
        self.0
            .terms()
            .map(|(&power, coefficient)| (power, coefficient))
    }

    pub fn coefficient(&self, power: i32) -> Expr {
        self.0
            .as_map()
            .get(&power)
            .cloned()
            .unwrap_or_else(|| Expr::integer(0))
    }

    /// Strictly negative powers. This projection has Rota–Baxter weight −1.
    pub fn pole_part(&self) -> Self {
        let mut poles = Self::default();
        for (&power, coefficient) in self.0.as_map().range(..0) {
            poles.0.add_expanded_term(power, coefficient.clone());
        }
        poles
    }

    /// Certify every pole coefficient as a rational polynomial in the given
    /// symbols of at most `max_degree` weighted degree. Use weight 1 for
    /// momenta, 2 for squared invariants and masses, and 0 for constant symbols.
    /// Unsupported coefficient expressions fail certification, not necessarily locality.
    pub fn certify_local_poles(
        &self,
        weights: &BTreeMap<Symbol, u32>,
        max_degree: i128,
    ) -> Result<(), LocalityError> {
        for (&power, coefficient) in self.0.as_map().range(..0) {
            let polynomial = Polynomial::from_expr(coefficient)
                .map_err(|source| LocalityError::NotPolynomial { power, source })?;
            for (monomial, _) in polynomial.terms() {
                let mut degree = 0i128;
                for (symbol, &exponent) in polynomial.variables().iter().zip(monomial) {
                    if exponent == 0 {
                        continue;
                    }
                    let weight =
                        weights
                            .get(symbol)
                            .ok_or_else(|| LocalityError::UnlistedSymbol {
                                power,
                                symbol: symbol.clone(),
                            })?;
                    degree += i128::from(exponent) * i128::from(*weight);
                }
                if degree > max_degree {
                    return Err(LocalityError::Degree {
                        power,
                        degree,
                        max_degree,
                    });
                }
            }
        }
        Ok(())
    }
}

/// A pole could not be certified local in the specified polynomial ring.
#[derive(Debug, Error)]
pub enum LocalityError {
    #[error("the coefficient of ε^{power} is not in the polynomial fragment: {source}")]
    NotPolynomial { power: i32, source: PolynomialError },
    #[error("the coefficient of ε^{power} contains unlisted symbol {symbol:?}")]
    UnlistedSymbol { power: i32, symbol: Symbol },
    #[error("the coefficient of ε^{power} has weighted degree {degree}, above {max_degree}")]
    Degree {
        power: i32,
        degree: i128,
        max_degree: i128,
    },
}

/// Failure in the shared recursion, exact Laurent arithmetic, or the bare rule.
#[derive(Debug, Error)]
pub enum MsError<E> {
    #[error(transparent)]
    Hopf(#[from] HopfError),
    #[error(transparent)]
    Coefficient(#[from] ExprError),
    #[error("Laurent exponent does not fit in i32")]
    ExponentOverflow,
    #[error(transparent)]
    Laurent(LaurentError),
    #[error("bare graph evaluation failed")]
    Rule(#[source] E),
}

impl<E> From<LaurentError> for MsError<E> {
    fn from(error: LaurentError) -> Self {
        match error {
            LaurentError::Coefficient(error) => Self::Coefficient(error),
            LaurentError::ExponentOverflow => Self::ExponentOverflow,
            error => Self::Laurent(error),
        }
    }
}

pub(super) struct MinimalSubtraction<E>(PhantomData<fn() -> E>);

impl<E> MinimalSubtraction<E> {
    pub(super) const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<E> RotaBaxterTarget for MinimalSubtraction<E> {
    type Value = MsLaurentSeries;
    type Error = MsError<E>;

    fn zero(&self) -> Result<Self::Value, Self::Error> {
        Ok(MsLaurentSeries::default())
    }

    fn one(&self) -> Result<Self::Value, Self::Error> {
        Ok(MsLaurentSeries::from_terms([(0, Expr::integer(1))])?)
    }

    fn add(&self, left: &Self::Value, right: &Self::Value) -> Result<Self::Value, Self::Error> {
        let support = |series: &MsLaurentSeries| {
            series
                .terms()
                .map(|(power, c)| (power, c.clone()))
                .collect::<Vec<_>>()
        };
        let mut result = MsLaurentSeries::default();
        for term in OrderedTermIter::add(&support(left), &support(right), &CanonicalRing) {
            let (power, coefficient) = term.map_err(|error| match error {
                SeriesError::Cancelled(e) => LaurentError::Cancelled(e),
                SeriesError::Scalar(e) => match e {},
                _ => unreachable!("ordered addition does not combine exponents or divide"),
            })?;
            result.0.add_expanded_term(power, coefficient);
        }
        Ok(result)
    }

    fn multiply(
        &self,
        left: &Self::Value,
        right: &Self::Value,
    ) -> Result<Self::Value, Self::Error> {
        Ok(MsLaurentSeries(
            left.0.multiply_expanded(&right.0, &mut CancelOnly)?,
        ))
    }

    fn scale(
        &self,
        value: &Self::Value,
        coefficient: &BigRational,
    ) -> Result<Self::Value, Self::Error> {
        let scalar = Expr::from_normalized_rational(coefficient.clone());
        Ok(MsLaurentSeries::from_terms(value.terms().map(|(p, c)| {
            (p, Expr::mul([scalar.clone(), c.clone()]))
        }))?)
    }

    fn project(&self, value: &Self::Value) -> Result<Self::Value, Self::Error> {
        Ok(value.pole_part())
    }
}
