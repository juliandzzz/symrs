use std::{cmp::Ordering, collections::BTreeMap};

use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::linear::CanonicalRing;
use symrs_algebra::series::{OrderedTermIter, SeriesError};

use super::{LaurentError, MAX_LAURENT_EXPONENT_MAGNITUDE, MAX_LAURENT_SERIES_TERMS};

const MAX_EXPONENT_MAGNITUDE: i64 = MAX_LAURENT_EXPONENT_MAGNITUDE;
pub(super) const INFINITY: i64 = i64::MAX;

#[derive(Clone)]
pub(super) struct LaurentData {
    pub(super) lower_bound: i64,
    pub(super) known_through: i64,
    pub(super) coefficients: Vec<(i64, BigRational)>,
}

impl LaurentData {
    pub(super) fn rational(value: BigRational) -> Self {
        if value.is_zero() {
            return Self {
                lower_bound: INFINITY,
                known_through: INFINITY,
                coefficients: Vec::new(),
            };
        }
        Self {
            lower_bound: 0,
            known_through: INFINITY,
            coefficients: vec![(0, value)],
        }
    }
    pub(super) fn coordinate(degree: i64, left: bool) -> Self {
        Self {
            lower_bound: degree,
            known_through: INFINITY,
            coefficients: vec![(
                degree,
                BigRational::from_integer(if left { (-1).into() } else { 1.into() }),
            )],
        }
    }
    pub(super) fn zero() -> Self {
        Self::rational(BigRational::zero())
    }
    pub(super) fn one() -> Self {
        Self::rational(BigRational::one())
    }
    pub(super) fn coefficient(&self, degree: i64) -> BigRational {
        self.coefficients
            .binary_search_by_key(&degree, |term| term.0)
            .map(|index| self.coefficients[index].1.clone())
            .unwrap_or_else(|_| BigRational::zero())
    }
    pub(super) fn valuation(&self) -> Option<(i64, BigRational)> {
        self.coefficients.first().cloned()
    }
    pub(super) fn retained(self, order: usize) -> Result<BTreeMap<i32, BigRational>, LaurentError> {
        let order_i32 = i32::try_from(order).expect("bounded order fits i32");
        if self.known_through != INFINITY && self.known_through < i64::from(order_i32) {
            return Err(LaurentError::InsufficientExpansionOrder {
                requested: order_i32,
                maximum: to_i32(self.known_through)?,
            });
        }
        self.coefficients
            .into_iter()
            .filter(|(exponent, _)| *exponent <= i64::from(order_i32))
            .map(|(exponent, coefficient)| {
                crate::check_cancelled()?;
                Ok((to_i32(exponent)?, coefficient))
            })
            .collect()
    }
    pub(super) fn two_sided_sign(&self) -> Result<Option<Ordering>, LaurentError> {
        match self.valuation() {
            Some((valuation, _)) if valuation % 2 != 0 => Ok(None),
            Some((_, leading)) => Ok(Some(leading.cmp(&BigRational::zero()))),
            None if self.exact() => Ok(Some(Ordering::Equal)),
            None => Err(self.undetermined_leading_term()),
        }
    }
    pub(super) fn undetermined_leading_term(&self) -> LaurentError {
        LaurentError::LeadingTermUndetermined {
            through: match to_i32(self.known_through) {
                Ok(through) => through,
                Err(error) => return error,
            },
        }
    }
    pub(super) fn exact(&self) -> bool {
        self.known_through == INFINITY
    }
    pub(super) fn exact_constant(&self) -> bool {
        self.exact() && self.coefficients.iter().all(|(degree, _)| *degree == 0)
    }
}

pub(super) fn add_laurent(a: &LaurentData, b: &LaurentData) -> Result<LaurentData, LaurentError> {
    if a.lower_bound == INFINITY {
        return Ok(b.clone());
    }
    if b.lower_bound == INFINITY {
        return Ok(a.clone());
    }
    let known = a.known_through.min(b.known_through);
    let terms = OrderedTermIter::add(&a.coefficients, &b.coefficients, &CanonicalRing);
    collect_terms(a.lower_bound.min(b.lower_bound), known, terms)
}

pub(super) fn multiply_laurent(
    a: &LaurentData,
    b: &LaurentData,
) -> Result<LaurentData, LaurentError> {
    crate::check_cancelled()?;
    if a.lower_bound == INFINITY || b.lower_bound == INFINITY {
        return Ok(LaurentData::zero());
    }
    let lower = checked_exp_add(a.lower_bound, b.lower_bound)?;
    let known =
        bound_add(a.known_through, b.lower_bound)?.min(bound_add(b.known_through, a.lower_bound)?);
    let terms = OrderedTermIter::mul(
        &a.coefficients,
        &b.coefficients,
        known.checked_add(1),
        &CanonicalRing,
    );
    collect_terms(lower, known, terms)
}

fn collect_terms(
    lower: i64,
    known: i64,
    terms: impl Iterator<Item = Result<(i64, BigRational), SeriesError<std::convert::Infallible>>>,
) -> Result<LaurentData, LaurentError> {
    let mut support = Vec::new();
    for term in terms {
        let (degree, coefficient) = term.map_err(|error| match error {
            SeriesError::Cancelled(error) => LaurentError::Cancelled(error),
            _ => LaurentError::ExponentLimitExceeded {
                requested: i64::MAX,
                maximum: MAX_EXPONENT_MAGNITUDE,
            },
        })?;
        if degree > known {
            break;
        }
        if support.len() >= MAX_LAURENT_SERIES_TERMS {
            return Err(LaurentError::TermLimitExceeded {
                maximum: MAX_LAURENT_SERIES_TERMS,
            });
        }
        support.push((check_exp(degree)?, coefficient));
    }
    Ok(normalized_data(lower, known, support))
}

pub(super) fn normalized_data(
    mut lower: i64,
    known: i64,
    mut terms: Vec<(i64, BigRational)>,
) -> LaurentData {
    terms.retain(|(degree, c)| !c.is_zero() && (known == INFINITY || *degree <= known));
    if let Some(&(leading, _)) = terms.first() {
        lower = leading;
    } else if known == INFINITY {
        lower = INFINITY;
    }
    LaurentData {
        lower_bound: lower,
        known_through: known,
        coefficients: terms,
    }
}

fn bound_add(bound: i64, amount: i64) -> Result<i64, LaurentError> {
    if bound == INFINITY {
        return Ok(INFINITY);
    }
    bound
        .checked_add(amount)
        .ok_or(LaurentError::ExponentLimitExceeded {
            requested: i64::MAX,
            maximum: MAX_EXPONENT_MAGNITUDE,
        })
}
pub(super) fn checked_exp_add(a: i64, b: i64) -> Result<i64, LaurentError> {
    let n = a
        .checked_add(b)
        .ok_or(LaurentError::ExponentLimitExceeded {
            requested: i64::MAX,
            maximum: MAX_EXPONENT_MAGNITUDE,
        })?;
    check_exp(n)
}
pub(super) fn checked_exp_mul(a: i64, b: i64) -> Result<i64, LaurentError> {
    let n = a
        .checked_mul(b)
        .ok_or(LaurentError::ExponentLimitExceeded {
            requested: i64::MAX,
            maximum: MAX_EXPONENT_MAGNITUDE,
        })?;
    check_exp(n)
}
pub(super) fn check_exp(n: i64) -> Result<i64, LaurentError> {
    if !(-MAX_EXPONENT_MAGNITUDE..=MAX_EXPONENT_MAGNITUDE).contains(&n) {
        Err(LaurentError::ExponentLimitExceeded {
            requested: n,
            maximum: MAX_EXPONENT_MAGNITUDE,
        })
    } else {
        Ok(n)
    }
}
pub(super) fn to_i32(n: i64) -> Result<i32, LaurentError> {
    i32::try_from(n).map_err(|_| LaurentError::ExponentLimitExceeded {
        requested: n,
        maximum: MAX_EXPONENT_MAGNITUDE,
    })
}
