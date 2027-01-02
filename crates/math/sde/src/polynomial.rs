//! State-polynomial action shared by Dynkin rows and backward PDE residuals.

use std::collections::{BTreeMap, BTreeSet};

use symrs::math::parametric::symbolic::{ExpansionError, SymbolicExpansion};
use symrs::simplification::combine_fractional_powers;
use symrs::{DomainCondition, Expr, Symbol, SymbolicExprMatrix, check_cancelled};

pub(super) type Terms = BTreeMap<Vec<u32>, Expr>;

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct Generator {
    terms: Vec<Term>,
    domain: Vec<DomainCondition>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct Term {
    derivative: Derivative,
    coefficient: Terms,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Derivative {
    Value,
    First(usize),
    Second(usize, usize),
}

impl Generator {
    pub(super) fn project(
        states: &[Symbol],
        drift: &[Expr],
        covariance: &SymbolicExprMatrix,
        potential: Option<&Expr>,
    ) -> Result<Self, ExpansionError> {
        let mut terms = Vec::new();
        let mut insert = |derivative, value: &Expr| -> Result<(), ExpansionError> {
            let coefficient = project(value, states)?;
            if !coefficient.is_empty() {
                terms.push(Term {
                    derivative,
                    coefficient,
                });
            }
            Ok(())
        };
        if let Some(value) = potential {
            insert(Derivative::Value, value)?;
        }
        for (i, value) in drift.iter().enumerate() {
            insert(Derivative::First(i), value)?;
        }
        for (i, j, value) in covariance.iter_stored().filter(|(i, j, _)| i <= j) {
            check_cancelled()?;
            insert(
                Derivative::Second(i, j),
                &combine_fractional_powers(value, None),
            )?;
        }
        let domain = drift
            .iter()
            .chain(potential)
            .flat_map(Expr::domain_conditions)
            .chain(covariance.domain_conditions())
            .cloned()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        Ok(Self { terms, domain })
    }

    pub(super) fn domain(&self) -> &[DomainCondition] {
        &self.domain
    }

    pub(super) fn raises_degree(&self) -> bool {
        self.terms.iter().any(|term| {
            let order = match term.derivative {
                Derivative::Value => 0,
                Derivative::First(_) => 1,
                Derivative::Second(_, _) => 2,
            };
            term.coefficient.keys().any(|p| !within_order(p, order))
        })
    }

    /// Accumulate the action on a single monomial; the upper triangle already
    /// counts both mixed partials, so only diagonal entries carry a half.
    pub(super) fn accumulate(
        &self,
        powers: &[u32],
        scale: &Expr,
        out: &mut Terms,
    ) -> Result<(), ExpansionError> {
        for term in &self.terms {
            check_cancelled()?;
            let factor = match term.derivative {
                Derivative::Value => scale.clone(),
                Derivative::First(i) if powers[i] != 0 => scale * Expr::integer(powers[i]),
                Derivative::Second(i, j) if powers[i] > 0 && powers[j] > u32::from(i == j) => {
                    let numerator = u64::from(powers[i]) * u64::from(powers[j] - u32::from(i == j));
                    scale
                        * Expr::rational(numerator, if i == j { 2 } else { 1 })
                            .expect("positive denominator")
                }
                _ => continue,
            };
            let mut reduced = powers.to_vec();
            match term.derivative {
                Derivative::Value => {}
                Derivative::First(i) => reduced[i] -= 1,
                Derivative::Second(i, j) => {
                    reduced[i] -= 1;
                    reduced[j] -= 1;
                }
            }
            for (shift, coefficient) in &term.coefficient {
                check_cancelled()?;
                let powers = reduced
                    .iter()
                    .zip(shift)
                    .map(|(a, b)| a.checked_add(*b).ok_or(ExpansionError::DegreeOverflow))
                    .collect::<Result<Vec<_>, _>>()?;
                let value = &factor * coefficient;
                match out.entry(powers) {
                    std::collections::btree_map::Entry::Vacant(slot) => {
                        slot.insert(value);
                    }
                    std::collections::btree_map::Entry::Occupied(mut slot) => {
                        *slot.get_mut() += value;
                        if slot.get().is_zero() {
                            slot.remove();
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

pub(super) fn within_order(powers: &[u32], order: u32) -> bool {
    powers
        .iter()
        .copied()
        .try_fold(order, u32::checked_sub)
        .is_some()
}

/// Split only at occupied powers, keeping arbitrary state-free factors opaque.
/// Guards are retained by the process (or restored on the PDE residual).
pub(super) fn project(value: &Expr, states: &[Symbol]) -> Result<Terms, ExpansionError> {
    check_cancelled()?;
    if value.is_zero() {
        return Ok(Terms::new());
    }
    let value = value.without_conditions();
    let symbols = symrs::free_symbols(&value);
    let mut terms = Terms::from([(vec![0; states.len()], value)]);
    for (i, state) in states
        .iter()
        .enumerate()
        .filter(|(_, s)| symbols.contains(*s))
    {
        let ring =
            SymbolicExpansion::new(state, |node, s| node.as_symbol() == Some(s), Expr::is_zero);
        let mut next = Terms::new();
        for (mut powers, coefficient) in terms {
            for (degree, value) in ring.polynomial(&coefficient)? {
                check_cancelled()?;
                powers[i] = u32::try_from(degree).map_err(|_| ExpansionError::DegreeOverflow)?;
                next.insert(powers.clone(), value);
            }
        }
        terms = next;
    }
    Ok(terms)
}
