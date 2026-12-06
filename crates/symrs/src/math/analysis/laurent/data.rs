use std::{cmp::Ordering, collections::BTreeMap};

use num_rational::BigRational;
use num_traits::{One, Zero};

use super::{LaurentError, MAX_LAURENT_EXPONENT_MAGNITUDE, MAX_LAURENT_SERIES_TERMS};

const MAX_EXPONENT_MAGNITUDE: i64 = MAX_LAURENT_EXPONENT_MAGNITUDE;
pub(super) const INFINITY: i64 = i64::MAX;

#[derive(Clone)]
pub(super) struct LaurentData {
    pub(super) lower_bound: i64,
    pub(super) known_through: i64,
    pub(super) coefficients: BTreeMap<i64, BigRational>,
}

impl LaurentData {
    pub(super) fn rational(value: BigRational) -> Self {
        let coefficients = if value.is_zero() {
            BTreeMap::new()
        } else {
            BTreeMap::from([(0, value)])
        };
        Self {
            lower_bound: coefficients
                .first_key_value()
                .map_or(INFINITY, |(&degree, _)| degree),
            known_through: INFINITY,
            coefficients,
        }
    }
    pub(super) fn coordinate(degree: i64, left: bool) -> Self {
        Self {
            lower_bound: degree,
            known_through: INFINITY,
            coefficients: BTreeMap::from([(
                degree,
                BigRational::from_integer(if left { (-1).into() } else { 1.into() }),
            )]),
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
            .get(&degree)
            .cloned()
            .unwrap_or_else(BigRational::zero)
    }
    pub(super) fn valuation(&self) -> Option<(i64, BigRational)> {
        self.coefficients
            .first_key_value()
            .map(|(&degree, c)| (degree, c.clone()))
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
            .map(|(exponent, coefficient)| Ok((to_i32(exponent)?, coefficient)))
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
            through: i32::try_from(self.known_through).expect("bounded finite precision"),
        }
    }
    pub(super) fn exact(&self) -> bool {
        self.known_through == INFINITY
    }
    pub(super) fn exact_constant(&self) -> bool {
        self.exact() && self.coefficients.keys().all(|degree| *degree == 0)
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
    let mut terms = BTreeMap::new();
    for (degree, coefficient) in a.coefficients.iter().chain(b.coefficients.iter()) {
        if *degree > known {
            continue;
        }
        let entry = terms.entry(*degree).or_insert_with(BigRational::zero);
        *entry += coefficient;
        if entry.is_zero() {
            terms.remove(degree);
        }
    }
    if terms.len() > MAX_LAURENT_SERIES_TERMS {
        return Err(LaurentError::TermLimitExceeded {
            maximum: MAX_LAURENT_SERIES_TERMS,
        });
    }
    let exact = a.exact() && b.exact();
    Ok(normalized_data(
        a.lower_bound.min(b.lower_bound),
        if exact { INFINITY } else { known },
        terms,
    ))
}

pub(super) fn multiply_laurent(
    a: &LaurentData,
    b: &LaurentData,
) -> Result<LaurentData, LaurentError> {
    if a.lower_bound == INFINITY || b.lower_bound == INFINITY {
        return Ok(LaurentData::zero());
    }
    let lower = checked_exp_add(a.lower_bound, b.lower_bound)?;
    let known =
        bound_add(a.known_through, b.lower_bound).min(bound_add(b.known_through, a.lower_bound));
    let exact = a.exact() && b.exact();
    let mut terms = BTreeMap::new();
    for (&i, x) in &a.coefficients {
        for (&j, y) in &b.coefficients {
            let degree = checked_exp_add(i, j)?;
            if degree > known {
                continue;
            }
            let product = x * y;
            let entry = terms.entry(degree).or_insert_with(BigRational::zero);
            *entry += product;
            if entry.is_zero() {
                terms.remove(&degree);
            }
            if terms.len() > MAX_LAURENT_SERIES_TERMS {
                return Err(LaurentError::TermLimitExceeded {
                    maximum: MAX_LAURENT_SERIES_TERMS,
                });
            }
        }
    }
    Ok(normalized_data(
        lower,
        if exact { INFINITY } else { known },
        terms,
    ))
}

pub(super) fn normalized_data(
    mut lower: i64,
    known: i64,
    mut terms: BTreeMap<i64, BigRational>,
) -> LaurentData {
    terms.retain(|degree, c| !c.is_zero() && (known == INFINITY || *degree <= known));
    if let Some((&leading, _)) = terms.first_key_value() {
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

fn bound_add(bound: i64, amount: i64) -> i64 {
    if bound == INFINITY {
        INFINITY
    } else {
        bound.saturating_add(amount)
    }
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
    if n.abs() > MAX_EXPONENT_MAGNITUDE {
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
