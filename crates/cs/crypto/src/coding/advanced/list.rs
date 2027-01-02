//! Multiplicity interpolation and Roth–Ruckenstein series lifting.

use std::collections::{BTreeMap, BTreeSet};

use symrs_algebra::linear::sparse_zp64::SparseMatrixZp64;
use symrs_algebra::modular::{Zp64, finite_field::PrimeField};

use super::AdvancedCodeError;
use crate::coding::ReedSolomonCode;

/// Bounds the interpolation matrix and the number of root candidates examined.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ListDecodingLimits {
    max_multiplicity: usize,
    max_interpolation_cells: usize,
    max_root_trials: usize,
}

impl Default for ListDecodingLimits {
    fn default() -> Self {
        Self {
            max_multiplicity: 64,
            max_interpolation_cells: 1_000_000,
            max_root_trials: 1_000_000,
        }
    }
}

impl ListDecodingLimits {
    #[must_use]
    pub const fn with_max_multiplicity(mut self, limit: usize) -> Self {
        self.max_multiplicity = limit;
        self
    }

    #[must_use]
    pub const fn with_max_interpolation_cells(mut self, limit: usize) -> Self {
        self.max_interpolation_cells = limit;
        self
    }

    #[must_use]
    pub const fn with_max_root_trials(mut self, limit: usize) -> Self {
        self.max_root_trials = limit;
        self
    }
}

/// A decoded polynomial, its evaluation codeword, and the number of errors corrected.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ListDecodingCandidate {
    pub coefficients: Vec<u64>,
    pub codeword: Vec<u64>,
    pub distance: usize,
}

/// Largest integer error radius strictly below the Johnson threshold.
pub fn johnson_radius(code: &ReedSolomonCode<PrimeField>) -> usize {
    let n = code.length();
    let n_k = n * (code.dimension() - 1);
    n - n_k.isqrt() - 1
}

/// Sudan decoding: interpolate with multiplicity one, or report its degree limit.
pub fn sudan_list_decode(
    code: &ReedSolomonCode<PrimeField>,
    received: &[u64],
    radius: usize,
    limits: ListDecodingLimits,
) -> Result<Vec<ListDecodingCandidate>, AdvancedCodeError> {
    decode(
        code,
        received,
        radius,
        1.min(limits.max_multiplicity),
        limits,
    )
}

/// Guruswami–Sudan decoding, choosing the first feasible multiplicity.
/// Returns all candidates (or a resource error), never a truncated list.
pub fn guruswami_sudan_list_decode(
    code: &ReedSolomonCode<PrimeField>,
    received: &[u64],
    radius: usize,
    limits: ListDecodingLimits,
) -> Result<Vec<ListDecodingCandidate>, AdvancedCodeError> {
    decode(code, received, radius, limits.max_multiplicity, limits)
}

type Bivariate = BTreeMap<(usize, usize), u64>;

fn decode(
    code: &ReedSolomonCode<PrimeField>,
    received: &[u64],
    radius: usize,
    max_multiplicity: usize,
    limits: ListDecodingLimits,
) -> Result<Vec<ListDecodingCandidate>, AdvancedCodeError> {
    let field = *code.field();
    let samples = code.validated_samples(received)?;
    if radius > johnson_radius(code) {
        return Err(AdvancedCodeError::InterpolationDegree);
    }
    let weight = code.dimension() - 1;
    let agreement = code.length() - radius;
    let roots = if weight == 0 {
        received
            .iter()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .map(|&y| vec![y])
            .collect()
    } else {
        let q = interpolate(code, samples, agreement, weight, max_multiplicity, limits)?;
        lift_roots(field, q, code.dimension(), limits.max_root_trials)?
    };
    let mut candidates = Vec::new();
    for coefficients in roots {
        let codeword = code.encode(&coefficients)?;
        let distance = received
            .iter()
            .zip(&codeword)
            .filter(|(a, b)| a != b)
            .count();
        if distance <= radius {
            candidates.push(ListDecodingCandidate {
                coefficients,
                codeword,
                distance,
            });
        }
    }
    Ok(candidates)
}

fn interpolate<'a>(
    code: &ReedSolomonCode<PrimeField>,
    samples: impl Iterator<Item = (&'a u64, &'a u64)>,
    agreement: usize,
    weight: usize,
    max_multiplicity: usize,
    limits: ListDecodingLimits,
) -> Result<Bivariate, AdvancedCodeError> {
    let (m, degree, rows, columns) = interpolation_shape(
        code.length(),
        agreement,
        weight,
        max_multiplicity,
        limits.max_interpolation_cells,
    )?;
    let monomials: Vec<_> = (0..=degree / weight)
        .flat_map(|j| (0..=degree - weight * j).map(move |i| (i, j)))
        .collect();
    let orders: Vec<_> = (0..m)
        .flat_map(|a| (0..m - a).map(move |b| (a, b)))
        .collect();
    let field = *code.field();
    let mut entries = Vec::new();
    for (point, (&x, &y)) in samples.enumerate() {
        let x_coeffs = shifted_powers(field, x, degree, m);
        let y_coeffs = shifted_powers(field, y, degree / weight, m);
        let row_base = point * orders.len();
        for (row, &(a, b)) in orders.iter().enumerate() {
            for (column, &(i, j)) in monomials.iter().enumerate() {
                let value = field.multiply(x_coeffs[i][a], y_coeffs[j][b]);
                if value != 0 {
                    entries.push((row_base + row, column, value));
                }
            }
        }
    }
    let matrix = SparseMatrixZp64::from_triplets(
        Zp64::new(field.characteristic()).unwrap(),
        rows,
        columns,
        entries,
    )
    .expect("interpolation triplets lie inside their declared shape");
    let kernel = matrix
        .try_nullspace()
        .map_err(crate::coding::LinearCodeError::from)?
        .ok_or(AdvancedCodeError::Budget)?;
    Ok(monomials
        .into_iter()
        .zip(&kernel[0])
        .filter_map(|(monomial, &c)| (c != 0).then_some((monomial, c)))
        .collect())
}

fn interpolation_shape(
    length: usize,
    agreement: usize,
    weight: usize,
    max_m: usize,
    budget: usize,
) -> Result<(usize, usize, usize, usize), AdvancedCodeError> {
    for m in 1..=max_m {
        let m_wide = m as u128;
        let rows = length as u128 * m_wide * (m_wide + 1) / 2;
        if rows > budget as u128 {
            return Err(AdvancedCodeError::Budget);
        }
        let maximum = m_wide * agreement as u128 - 1;
        if weighted_monomial_count(maximum, weight) <= rows {
            continue;
        }
        let (mut lower, mut upper) = (0, maximum);
        while lower < upper {
            let mid = lower + (upper - lower) / 2;
            if weighted_monomial_count(mid, weight) <= rows {
                lower = mid + 1;
            } else {
                upper = mid;
            }
        }
        let columns = weighted_monomial_count(lower, weight);
        if columns > budget as u128 || rows * columns > budget as u128 {
            return Err(AdvancedCodeError::Budget);
        }
        return Ok((m, lower as usize, rows as usize, columns as usize));
    }
    Err(AdvancedCodeError::InterpolationDegree)
}

fn weighted_monomial_count(degree: u128, weight: usize) -> u128 {
    let weight = weight as u128;
    let y_count = degree / weight + 1;
    y_count * (degree + 1) - weight * y_count * (y_count - 1) / 2
}

/// Table of Hasse coefficients: row i is `(value + X)^i mod X^terms`.
fn shifted_powers(field: PrimeField, value: u64, degree: usize, terms: usize) -> Vec<Vec<u64>> {
    let mut rows = vec![vec![0; terms]; degree + 1];
    rows[0][0] = 1;
    for i in 1..=degree {
        for j in 0..terms {
            let constant = field.multiply(rows[i - 1][j], value);
            rows[i][j] = field.add(constant, if j == 0 { 0 } else { rows[i - 1][j - 1] });
        }
    }
    rows
}

fn lift_roots(
    field: PrimeField,
    q: Bivariate,
    dimension: usize,
    mut trials: usize,
) -> Result<Vec<Vec<u64>>, AdvancedCodeError> {
    let mut states = vec![(Vec::new(), strip_x_factor(q))];
    for _ in 0..dimension {
        let mut next = Vec::new();
        for (prefix, q) in states {
            let modulus =
                usize::try_from(field.characteristic()).map_err(|_| AdvancedCodeError::Budget)?;
            trials = trials
                .checked_sub(modulus)
                .ok_or(AdvancedCodeError::Budget)?;
            let at_zero: Vec<_> = q
                .range((0, 0)..(1, 0))
                .map(|(&(_, j), &c)| (j, c))
                .collect();
            for y in 0..field.characteristic() {
                let eval = at_zero.iter().fold(0, |sum, &(j, c)| {
                    field.add(sum, field.multiply(c, field.pow(y, j as u64)))
                });
                if eval == 0 {
                    let mut coefficients = prefix.clone();
                    coefficients.push(y);
                    next.push((coefficients, substitute(field, &q, y)));
                }
            }
        }
        states = next;
    }
    Ok(states
        .into_iter()
        .filter_map(|(prefix, q)| q.keys().all(|&(_, j)| j != 0).then_some(prefix))
        .collect())
}

fn substitute(field: PrimeField, q: &Bivariate, y: u64) -> Bivariate {
    let degree = q.keys().map(|&(_, j)| j).max().unwrap();
    let powers = shifted_powers(field, y, degree, degree + 1);
    let mut expanded = Bivariate::new();
    for (&(i, j), &c) in q {
        for (b, &coefficient) in powers[j].iter().take(j + 1).enumerate() {
            if coefficient != 0 {
                let entry = expanded.entry((i + b, b)).or_default();
                *entry = field.add(*entry, field.multiply(c, coefficient));
            }
        }
    }
    expanded.retain(|_, c| *c != 0);
    strip_x_factor(expanded)
}

fn strip_x_factor(q: Bivariate) -> Bivariate {
    let factor = q
        .first_key_value()
        .expect("injective substitution of a nonzero polynomial")
        .0
        .0;
    q.into_iter()
        .map(|((i, j), c)| ((i - factor, j), c))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn johnson_list_matches_exhaustive_search_beyond_unique_radius() {
        let field = PrimeField::new(7).unwrap();
        let code = ReedSolomonCode::new(field, 3, &[0, 1, 2, 3, 4, 5, 6]).unwrap();
        let limits = ListDecodingLimits::default();
        let radius = johnson_radius(&code);
        assert!(radius > code.correction_radius());
        let mut word = code.encode(&[1, 5, 4]).unwrap();
        for value in &mut word[..radius] {
            *value = field.add(*value, 1);
        }
        let list = guruswami_sudan_list_decode(&code, &word, radius, limits).unwrap();
        assert_eq!(list.len(), 5);
        let expected: Vec<_> = (0..343)
            .map(|i| vec![i / 49, i / 7 % 7, i % 7])
            .filter(|coefficients| {
                code.encode(coefficients)
                    .unwrap()
                    .iter()
                    .zip(&word)
                    .filter(|(a, b)| a != b)
                    .count()
                    <= radius
            })
            .collect();
        assert_eq!(
            list.iter()
                .map(|c| c.coefficients.clone())
                .collect::<Vec<_>>(),
            expected
        );
        assert!(list.iter().any(|c| c.coefficients == [1, 5, 4]));
        assert_eq!(
            sudan_list_decode(&code, &word, radius, limits),
            Err(AdvancedCodeError::InterpolationDegree)
        );
    }
}
