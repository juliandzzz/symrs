//! Sparse univariate views over the remaining polynomial ring. Unlike field
//! division, pseudo-division does not invert a parameter or discard its zeros.

use std::collections::{BTreeMap, BTreeSet};
use std::convert::Infallible;

use num_traits::{PrimInt, Unsigned};
use symrs_core::{Cancelled, check_cancelled};
use thiserror::Error;

use crate::{Monomial, Polynomial, PolynomialError, Symbol};

/// Group terms by powers of `variable`, retaining the other ambient variables
/// in their original order. Missing powers (including all powers of zero) are
/// omitted. Use `u64` keys when subsequent products can exceed `u32` degrees.
pub fn split_variable<D: Ord + From<u32>>(
    polynomial: &Polynomial,
    variable: &Symbol,
) -> Result<BTreeMap<D, Polynomial>, Cancelled> {
    check_cancelled()?;
    let mut coefficients = BTreeMap::new();
    let Ok(axis) = polynomial.variables().binary_search(variable) else {
        if !polynomial.is_zero() {
            coefficients.insert(D::from(0u32), polynomial.clone());
        }
        return Ok(coefficients);
    };
    let mut parameters = polynomial.variables().to_vec();
    parameters.remove(axis);
    for (powers, scalar) in polynomial {
        check_cancelled()?;
        let degree = D::from(powers[axis]);
        let coefficient = coefficients.entry(degree).or_insert_with(|| Polynomial {
            variables: parameters.clone(),
            terms: BTreeMap::new(),
        });
        let exponents = powers[..axis]
            .iter()
            .chain(&powers[axis + 1..])
            .copied()
            .collect();
        coefficient
            .terms
            .insert(Monomial(exponents), scalar.clone());
    }
    Ok(coefficients)
}

/// Reassemble a sparse polynomial from coefficients in the remaining variables.
/// The result uses the union of the coefficient rings and, for positive degree,
/// `variable`. Empty input denotes zero in Q.
///
/// # Errors
/// Fails on cancellation or if a coefficient ring contains `variable`.
pub fn join_variable(
    coefficients: BTreeMap<u32, Polynomial>,
    variable: &Symbol,
) -> Result<Polynomial, PolynomialError> {
    check_cancelled()?;
    let mut symbols = BTreeSet::new();
    for coefficient in coefficients.values() {
        check_cancelled()?;
        symbols.extend(coefficient.variables());
    }
    if symbols.contains(variable) {
        return Err(PolynomialError::UnsupportedExpression(format!(
            "coefficient ring contains the main variable {variable}"
        )));
    }
    if coefficients
        .last_key_value()
        .is_some_and(|(&power, _)| power != 0)
    {
        symbols.insert(variable);
    }
    let variables: Vec<_> = symbols.into_iter().cloned().collect();
    let main = variables.binary_search(variable).ok();
    let mut terms = BTreeMap::new();
    for (power, coefficient) in coefficients {
        let axes: Vec<_> = coefficient
            .variables()
            .iter()
            .map(|symbol| {
                variables
                    .binary_search(symbol)
                    .expect("coefficient ring is a subset")
            })
            .collect();
        for (powers, scalar) in coefficient {
            check_cancelled()?;
            let mut exponents = vec![0; variables.len()];
            if let Some(axis) = main {
                exponents[axis] = power;
            }
            for (&axis, exponent) in axes.iter().zip(powers) {
                exponents[axis] = exponent;
            }
            terms.insert(Monomial(exponents.into_boxed_slice()), scalar);
        }
    }
    Ok(Polynomial { variables, terms })
}

/// Work exposed to the caller's budget during one sparse pseudo-division.
#[derive(Clone, Copy, Debug)]
pub enum PseudoRemainderWork<'a> {
    /// Before eliminating the leading power, an upper bound on the number of
    /// term products, excluding the two leading terms which cancel by design.
    Step { term_bound: usize },
    /// Before each coefficient multiplication.
    Multiply {
        left: &'a Polynomial,
        right: &'a Polynomial,
    },
    /// Before subtracting a product from a possibly vacant power. `coefficients`
    /// counts occupied powers before this update.
    Subtract {
        coefficients: usize,
        previous: Option<&'a Polynomial>,
        product: &'a Polynomial,
    },
    /// Number of occupied powers and total sparse terms after cancellation.
    Reduced { coefficients: usize, terms: usize },
}

/// Arithmetic failures are distinct from a caller refusing more work.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum PseudoRemainderError<E> {
    #[error(transparent)]
    Cancelled(#[from] Cancelled),
    #[error(transparent)]
    Polynomial(#[from] PolynomialError),
    #[error("pseudo-division by the zero polynomial")]
    ZeroDivisor,
    #[error("pseudo-division term count overflow")]
    TermCountOverflow,
    #[error("pseudo-division budget: {0}")]
    Meter(E),
}

/// Reduce a sparse dividend without dividing in the parameter ring.
///
/// Where the divisor leading coefficient specializes to a nonzero value, the
/// result specializes to the field remainder times a nonzero scalar. Each actual
/// cancellation contributes one leading coefficient, not one per skipped degree;
/// the sign and the conventional fixed-power pseudo-remainder are not promised.
/// Both inputs use the nonzero-coefficient representation of [`split_variable`].
///
/// # Errors
/// Fails for a zero divisor, arithmetic overflow, cancellation, or a rejected
/// meter event. The meter can return `Ok::<_, Infallible>(())` for unbounded work.
pub fn pseudo_remainder<D: PrimInt + Unsigned, E>(
    dividend: BTreeMap<D, Polynomial>,
    divisor: &BTreeMap<D, Polynomial>,
    meter: impl FnMut(PseudoRemainderWork<'_>) -> Result<(), E>,
) -> Result<BTreeMap<D, Polynomial>, PseudoRemainderError<E>> {
    divide(dividend, divisor, None, meter)
}

/// Fraction-free division result, with both parts scaled by the same pivot power.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PseudoDivision<D> {
    pub quotient: BTreeMap<D, Polynomial>,
    pub remainder: BTreeMap<D, Polynomial>,
}

/// Return `Q, R` with `lc(B)^k A = Q B + R` and `deg R < deg B`.
/// Here `k` counts actual leading-term cancellations, not skipped powers;
/// division by a constant takes one scaling step and returns `A, 0`.
///
/// # Errors
/// Fails for a zero divisor, arithmetic overflow or cancellation.
pub fn pseudo_div_rem<D: PrimInt + Unsigned>(
    dividend: BTreeMap<D, Polynomial>,
    divisor: &BTreeMap<D, Polynomial>,
) -> Result<PseudoDivision<D>, PseudoRemainderError<Infallible>> {
    let mut quotient = BTreeMap::new();
    let remainder = divide(dividend, divisor, Some(&mut quotient), |_| Ok(()))?;
    let (&degree, pivot) = divisor.last_key_value().expect("division succeeded");
    if !degree.is_zero() {
        // Powers decrease strictly. Reading them back from low to high applies
        // each later pivot without rescaling the entire quotient at every step.
        let mut scale = Polynomial::one();
        for coefficient in quotient.values_mut().skip(1) {
            check_cancelled()?;
            scale = scale.mul(pivot)?;
            *coefficient = coefficient.mul(&scale)?;
        }
    }
    Ok(PseudoDivision {
        quotient,
        remainder,
    })
}

fn divide<D: PrimInt + Unsigned, E>(
    mut dividend: BTreeMap<D, Polynomial>,
    divisor: &BTreeMap<D, Polynomial>,
    mut quotient: Option<&mut BTreeMap<D, Polynomial>>,
    mut meter: impl FnMut(PseudoRemainderWork<'_>) -> Result<(), E>,
) -> Result<BTreeMap<D, Polynomial>, PseudoRemainderError<E>> {
    use PseudoRemainderError::{Meter, TermCountOverflow, ZeroDivisor};
    use PseudoRemainderWork::{Multiply, Reduced, Step, Subtract};

    check_cancelled()?;
    let (&degree, pivot) = divisor
        .last_key_value()
        .filter(|(_, c)| !c.is_zero())
        .ok_or(ZeroDivisor)?;
    if degree.is_zero() {
        if let Some(output) = quotient {
            *output = dividend;
        }
        return Ok(BTreeMap::new());
    }
    if dividend
        .last_key_value()
        .is_none_or(|(&power, _)| power < degree)
    {
        return Ok(dividend);
    }
    let tail_terms = term_count(divisor.range(..degree).map(|(_, c)| c))?;
    let mut terms = term_count(dividend.values())?;
    while let Some((&power, lead)) = dividend.last_key_value() {
        check_cancelled()?;
        if power < degree {
            break;
        }
        let bound = (terms - lead.term_count())
            .checked_mul(pivot.term_count())
            .and_then(|n| n.checked_add(tail_terms.checked_mul(lead.term_count())?))
            .ok_or(TermCountOverflow)?;
        meter(Step { term_bound: bound }).map_err(Meter)?;
        let (_, lead) = dividend.pop_last().expect("leading term was present");
        for coefficient in dividend.values_mut() {
            check_cancelled()?;
            meter(Multiply {
                left: coefficient,
                right: pivot,
            })
            .map_err(Meter)?;
            *coefficient = coefficient.mul(pivot)?;
        }
        let shift = power - degree;
        for (&exponent, coefficient) in divisor.range(..degree) {
            check_cancelled()?;
            meter(Multiply {
                left: &lead,
                right: coefficient,
            })
            .map_err(Meter)?;
            let product = lead.mul(coefficient)?;
            // exponent < degree, so the shifted power is strictly below power.
            let target = exponent + shift;
            meter(Subtract {
                coefficients: dividend.len(),
                previous: dividend.get(&target),
                product: &product,
            })
            .map_err(Meter)?;
            let difference = match dividend.remove(&target) {
                Some(previous) => previous - product,
                None => -product,
            };
            if !difference.is_zero() {
                dividend.insert(target, difference);
            }
        }
        if let Some(output) = &mut quotient {
            output.insert(shift, lead);
        }
        terms = term_count(dividend.values())?;
        meter(Reduced {
            coefficients: dividend.len(),
            terms,
        })
        .map_err(Meter)?;
    }
    Ok(dividend)
}

fn term_count<'a, E>(
    mut coefficients: impl Iterator<Item = &'a Polynomial>,
) -> Result<usize, PseudoRemainderError<E>> {
    coefficients.try_fold(0usize, |total, coefficient| {
        check_cancelled()?;
        total
            .checked_add(coefficient.term_count())
            .ok_or(PseudoRemainderError::TermCountOverflow)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Expr;

    fn p(value: Expr) -> Polynomial {
        Polynomial::from_expr(&value).unwrap()
    }

    #[test]
    fn sparse_split_keeps_parameter_ring_and_handles_absent_variables() {
        let x = Symbol::new("x");
        let input = p(Expr::add([
            Expr::symbol("a"),
            Expr::mul([Expr::symbol("z"), Expr::symbol("x")]),
        ]));
        let coefficients = split_variable::<u32>(&input, &x).unwrap();
        assert_eq!(
            coefficients[&0].variables(),
            &[Symbol::new("a"), Symbol::new("z")]
        );
        assert_eq!(coefficients[&0].to_expr(), Expr::symbol("a"));
        assert_eq!(coefficients[&1].to_expr(), Expr::symbol("z"));
        let absent = split_variable::<u64>(&input, &Symbol::new("y")).unwrap();
        assert_eq!(absent, BTreeMap::from([(0, input)]));
        assert!(
            split_variable::<u32>(&Polynomial::zero(), &x)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn skipped_degrees_scale_only_for_actual_cancellations() {
        let a = Expr::symbol("a");
        let b = Expr::symbol("b");
        let divisor = BTreeMap::from([(2u32, p(a.clone())), (0, p(b.clone()))]);
        let input = BTreeMap::from([(4, Polynomial::one()), (0, Polynomial::one())]);
        let result = pseudo_remainder(input, &divisor, |_| Ok::<_, ()>(())).unwrap();
        let expected = p(Expr::add([
            Expr::pow(a, 2).unwrap(),
            Expr::pow(b, 2).unwrap(),
        ]));
        assert_eq!(result, BTreeMap::from([(0, expected)]));
    }

    #[test]
    fn pseudo_division_reassembles_over_mixed_coefficient_rings() {
        let x = Symbol::new("x");
        let a = p(Expr::symbol("a"));
        let z = p(Expr::symbol("z"));
        let divisor = BTreeMap::from([(2u32, a.clone()), (0, z.clone())]);
        let input = BTreeMap::from([(6, Polynomial::one()), (0, a.clone())]);
        let result = pseudo_div_rem(input.clone(), &divisor).unwrap();
        let left = join_variable(input.clone(), &x).unwrap();
        let right = join_variable(divisor, &x).unwrap();
        assert_eq!(
            split_variable::<u32>(&right, &x).unwrap()[&2].to_expr(),
            a.to_expr()
        );
        assert_eq!(
            join_variable(split_variable(&right, &x).unwrap(), &x).unwrap(),
            right
        );
        let q = join_variable(result.quotient, &x).unwrap();
        let r = join_variable(result.remainder, &x).unwrap();
        let scale = a.mul(&a).unwrap().mul(&a).unwrap();
        assert!((q.mul(&right).unwrap().add(&r) - left.mul(&scale).unwrap()).is_zero());
        let constant = pseudo_div_rem(input.clone(), &BTreeMap::from([(0, a)])).unwrap();
        assert_eq!(constant.quotient, input);
        assert!(constant.remainder.is_empty());
        assert!(join_variable(BTreeMap::from([(1, right)]), &x).is_err());
    }

    #[test]
    fn wide_sparse_powers_and_preflight_budget() {
        let divisor = BTreeMap::from([(u64::MAX - 1, Polynomial::one()), (0, Polynomial::one())]);
        let input = BTreeMap::from([(u64::MAX, Polynomial::one()), (1, Polynomial::one())]);
        let refused = pseudo_remainder(input.clone(), &divisor, |work| match work {
            PseudoRemainderWork::Step { term_bound } => Err(term_bound),
            _ => panic!("arithmetic preceded the budget check"),
        });
        assert_eq!(refused, Err(PseudoRemainderError::Meter(2)));
        let result = pseudo_remainder(input, &divisor, |_| Ok::<_, ()>(())).unwrap();
        assert!(result.is_empty());
    }

    #[test]
    fn zero_divisor_constant_and_cancellation() {
        let input = BTreeMap::from([(1u32, Polynomial::one())]);
        let unlimited = |_: PseudoRemainderWork<'_>| Ok::<_, ()>(());
        assert_eq!(
            pseudo_remainder(input.clone(), &BTreeMap::new(), unlimited),
            Err(PseudoRemainderError::ZeroDivisor)
        );
        let constant = BTreeMap::from([(0, Polynomial::one())]);
        assert!(
            pseudo_remainder(input.clone(), &constant, unlimited)
                .unwrap()
                .is_empty()
        );
        let timed = symrs_core::with_timeout(std::time::Duration::ZERO, || {
            pseudo_remainder(input, &constant, unlimited)
        });
        assert_eq!(
            timed,
            Err(PseudoRemainderError::Cancelled(Cancelled::timeout()))
        );
    }
}
