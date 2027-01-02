//! Coefficients in a single flow coordinate over the field of inert symbols.

use std::collections::{BTreeMap, BTreeSet};

use num_rational::BigRational;
use symrs_algebra::{Polynomial, RationalFunction, RationalFunctionError};
use symrs_core::Symbol;

/// Exclude the regulator and all active directions for a connection, or just
/// the differentiation variable for a scalar Picard–Fuchs operator.
pub(in crate::flow) fn spectator_symbols<'a>(
    entries: impl Iterator<Item = &'a RationalFunction>,
    directions: &[Symbol],
    distinguished: &Symbol,
) -> Result<BTreeSet<Symbol>, symrs_core::Cancelled> {
    let mut spectators = BTreeSet::new();
    for entry in entries {
        symrs_core::check_cancelled()?;
        for symbol in entry
            .numerator()
            .variables()
            .iter()
            .chain(entry.denominator().variables())
        {
            if symbol != distinguished && !directions.contains(symbol) {
                spectators.insert(symbol.clone());
            }
        }
    }
    Ok(spectators)
}

/// First two coefficients of a nonzero polynomial in x − point, or at the
/// high-degree edge for infinity. The returned power is in x at infinity.
pub(in crate::flow) fn polynomial_jet(
    polynomial: &BTreeMap<u32, Polynomial>,
    point: Option<&RationalFunction>,
) -> Result<(u32, RationalFunction, RationalFunction), RationalFunctionError> {
    let Some(point) = point else {
        return Ok(edge_coefficients(polynomial, true));
    };
    if point.is_zero() {
        return Ok(edge_coefficients(polynomial, false));
    }
    // The kth Taylor coefficient of x^d at a ≠ 0 is binom(d,k) a^(d−k).
    let mut monomials = polynomial
        .iter()
        .map(|(&degree, coefficient)| {
            Ok::<_, RationalFunctionError>((
                degree,
                RationalFunction::from_polynomial(coefficient.clone()),
                point.pow(degree)?,
            ))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut first = None;
    for k in 0.. {
        symrs_core::check_cancelled()?;
        let mut sum = RationalFunction::zero();
        for (degree, coefficient, weight) in &mut monomials {
            if *degree < k {
                continue;
            }
            sum = sum.add(&coefficient.mul(weight)?)?;
            let ratio = BigRational::new((*degree - k).into(), (i64::from(k) + 1).into());
            *weight = weight
                .mul(&RationalFunction::from_rational(ratio))?
                .div(point)?;
        }
        if let Some((order, leading)) = first {
            return Ok((order, leading, sum));
        }
        if !sum.is_zero() {
            first = Some((k, sum));
        }
    }
    unreachable!("a translated nonzero polynomial has a leading coefficient")
}

fn edge_coefficients(
    polynomial: &BTreeMap<u32, Polynomial>,
    reverse: bool,
) -> (u32, RationalFunction, RationalFunction) {
    let (first, second) = if reverse {
        let first = polynomial.last_key_value();
        (first, first.and_then(|(degree, _)| degree.checked_sub(1)))
    } else {
        let first = polynomial.first_key_value();
        (first, first.and_then(|(degree, _)| degree.checked_add(1)))
    };
    let (&degree, first) = first.expect("nonzero polynomial");
    let next = second
        .and_then(|k| polynomial.get(&k))
        .cloned()
        .map_or_else(RationalFunction::zero, RationalFunction::from_polynomial);
    (
        degree,
        RationalFunction::from_polynomial(first.clone()),
        next,
    )
}
