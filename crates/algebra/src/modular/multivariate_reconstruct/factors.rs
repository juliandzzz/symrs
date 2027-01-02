//! Axis contents and residual degree bounds from unshifted specializations.

use super::{Zp64, lift::Terms, rays::Line};
use crate::modular::{half_gcd, reconstruction::evaluate};

#[derive(Default)]
pub(super) struct Factors {
    entries: Vec<Factor>,
    bounds: Vec<usize>,
}

struct Factor {
    axis: usize,
    column: usize,
    polynomial: Vec<u64>,
}

impl Factors {
    /// The monic GCD is the product of matching factors, with common
    /// multiplicities. It needs no splitting or matching of individual roots.
    pub(super) fn extract(field: Zp64, lines: &[Line]) -> Option<Self> {
        let mut entries = Vec::new();
        let mut bounds = Vec::new();
        for (axis, [first, second]) in lines.as_chunks::<2>().0.iter().enumerate() {
            let mut bound = 0;
            for (column, (a, b)) in first.columns.iter().zip(&second.columns).enumerate() {
                if a.is_empty() || b.is_empty() {
                    bound = bound.max(a.len().max(b.len()).saturating_sub(1));
                    continue;
                }
                let polynomial = half_gcd::gcd(field, a, b).ok()?;
                bound = bound.max(a.len().max(b.len()).checked_sub(polynomial.len())?);
                if polynomial.len() > 1 {
                    entries.push(Factor {
                        axis,
                        column,
                        polynomial,
                    });
                }
            }
            bounds.push(bound);
        }
        Some(Self { entries, bounds })
    }

    pub(super) fn bound(&self, axis: usize, degree: usize) -> usize {
        self.bounds.get(axis).map_or(degree, |&d| d.min(degree))
    }

    pub(super) fn total_degree(&self, residual: &[usize]) -> Option<usize> {
        let mut degrees = residual.to_vec();
        for factor in &self.entries {
            let d = &mut degrees[factor.column];
            *d = d.checked_add(factor.polynomial.len() - 1)?;
        }
        degrees
            .as_chunks::<2>()
            .0
            .iter()
            .try_fold(0, |total, [n, d]| Some(total.max(n.checked_add(*d)?)))
    }

    /// Divide the raw oracle by N_axis/D_axis. A zero of N_axis makes
    /// the quotient unavailable even when the original oracle is regular.
    pub(super) fn divide(&self, field: Zp64, point: &[u64], row: &mut [u64]) -> Option<()> {
        for factor in &self.entries {
            let value = evaluate(field, &factor.polynomial, point[factor.axis]);
            let y = &mut row[factor.column / 2];
            *y = if factor.column.is_multiple_of(2) {
                field.div(*y, value)?
            } else {
                field.mul(*y, value)
            };
        }
        Some(())
    }

    /// Restore in the original coordinates before projective normalization,
    /// image checks and support-keyed CRT. Equal powers can cancel.
    pub(super) fn restore(&self, field: Zp64, columns: &mut [Terms], limit: usize) -> Option<()> {
        for factor in &self.entries {
            let terms = &mut columns[factor.column];
            let residual = std::mem::take(terms);
            for (e, &c) in factor
                .polynomial
                .iter()
                .enumerate()
                .filter(|&(_, c)| *c != 0)
            {
                let e = u32::try_from(e).ok()?;
                for (powers, &value) in &residual {
                    symrs_core::check_cancelled().ok()?;
                    let mut powers = powers.clone();
                    powers[factor.axis] = powers[factor.axis].checked_add(e)?;
                    let coefficient = terms.entry(powers).or_default();
                    *coefficient = field.add(*coefficient, field.mul(c, value));
                }
            }
            terms.retain(|_, value| *value != 0);
            if terms.len() > limit {
                return None;
            }
        }
        Some(())
    }
}
