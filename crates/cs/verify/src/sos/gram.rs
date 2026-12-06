use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use symrs::math::solving::real_geometry::GeometryError;
use symrs::{Polynomial, Symbol};

use crate::polynomial::{ExpansionError, Work};

use super::basis::{Terms, add_powers, polynomial_from_terms, rational};
use super::rounding::{self, Projection, check_bits};
use super::{SosCertificate, SosError, SosOptions, new_work, sdp};

type Q = BigRational;

pub(super) struct Problem<'a> {
    variables: &'a [Symbol],
    options: SosOptions,
    target: Terms,
    columns: Vec<Terms>,
    free: Vec<(Vec<Vec<u32>>, Range<usize>)>,
    grams: Vec<Gram>,
}

struct Gram {
    basis: Vec<Vec<u32>>,
    start: usize,
}

impl<'a> Problem<'a> {
    pub(super) fn new(variables: &'a [Symbol], target: Terms, options: SosOptions) -> Self {
        Self {
            variables,
            options,
            target,
            columns: Vec::new(),
            free: Vec::new(),
            grams: Vec::new(),
        }
    }

    pub(super) fn add_free(
        &mut self,
        basis: Vec<Vec<u32>>,
        factor: &Terms,
        work: &mut Work,
    ) -> Result<(), SosError> {
        let start = self.columns.len();
        self.reserve_columns(basis.len())?;
        for monomial in &basis {
            work.charge(factor.len().max(1))?;
            self.columns.push(shift(factor, monomial));
        }
        self.free.push((basis, start..self.columns.len()));
        Ok(())
    }

    pub(super) fn add_gram(
        &mut self,
        basis: Vec<Vec<u32>>,
        mut image: impl FnMut(&[u32], &mut Work) -> Result<Terms, SosError>,
        work: &mut Work,
    ) -> Result<(), SosError> {
        let n = basis.len();
        self.reserve_columns(n * (n + 1) / 2)?;
        let start = self.columns.len();
        for (i, left) in basis.iter().enumerate() {
            for (j, right) in basis.iter().enumerate().skip(i) {
                let mut column = image(&add_powers(left, right), work)?;
                work.charge(column.len().max(1))?;
                if i != j {
                    let two = rational(2);
                    column.values_mut().for_each(|c| *c *= &two);
                }
                self.columns.push(column);
            }
        }
        self.grams.push(Gram { basis, start });
        Ok(())
    }

    pub(super) fn add_weighted_gram(
        &mut self,
        basis: Vec<Vec<u32>>,
        factor: &Terms,
        work: &mut Work,
    ) -> Result<(), SosError> {
        self.add_gram(basis, |p, _| Ok(shift(factor, p)), work)
    }

    pub(super) fn solve(&self, work: &mut Work) -> Result<Option<Solution>, SosError> {
        let Some(AffineCone { affine, active }) = self.eliminate(work)? else {
            return Ok(None);
        };
        if let Some(solution) = self.certify(&affine.origin, work)? {
            return Ok(Some(solution));
        }
        let directions: Vec<_> = affine
            .directions
            .iter()
            .filter(|direction| {
                self.grams
                    .iter()
                    .any(|g| g.coordinates().any(|index| !direction[index].is_zero()))
            })
            .collect();
        if directions.is_empty() {
            return Ok(None);
        }
        let (sizes, origin, cone_directions) =
            numerical_cone(&self.grams, &active, &affine.origin, &directions)?;
        let Some(candidate) = sdp::solve(
            &sizes,
            &origin,
            &cone_directions,
            self.options.max_iterations,
            1e-10,
        ) else {
            return Ok(None);
        };
        assert_eq!(candidate.len(), directions.len());
        let Some(candidate): Option<Vec<_>> = candidate.into_iter().map(Q::from_float).collect()
        else {
            return Ok(None);
        };
        // The extra strict search must not consume the singular-recovery budget.
        match self.project_strict(
            &active,
            &affine.origin,
            &directions,
            &candidate,
            &mut new_work(),
        ) {
            Ok(Some(solution)) => return Ok(Some(solution)),
            Ok(None)
            | Err(SosError::Expansion(ExpansionError::Limit(_)))
            | Err(SosError::Gram(GeometryError::ResourceLimit { .. })) => {}
            Err(error) => return Err(error),
        }

        let mut previous = vec![Q::zero(); candidate.len()];
        let mut denominator = 1;
        loop {
            let rounded: Vec<_> = candidate
                .iter()
                .map(|x| round_rational(x, denominator))
                .collect();
            if rounded != previous {
                let reconstructed = reconstruct(&affine.origin, &directions, &rounded, work)?;
                if let Some(solution) = self.certify(&reconstructed, work)? {
                    return Ok(Some(solution));
                }
                previous = rounded;
            }
            if denominator == self.options.max_denominator {
                return Ok(None);
            }
            denominator = denominator
                .saturating_mul(2)
                .min(self.options.max_denominator);
        }
    }

    // Disjoint monomial coefficient rows admit a linear-time Frobenius
    // projection. Coupled Putinar/Lie blocks or faces use rational affine
    // parameter recovery instead, including singular PSD Gram forms.
    fn project_strict(
        &self,
        active: &[Vec<usize>],
        origin: &[Q],
        directions: &[&Vec<Q>],
        candidate: &[Q],
        work: &mut Work,
    ) -> Result<Option<Solution>, SosError> {
        let [gram] = self.grams.as_slice() else {
            return Ok(None);
        };
        let n = gram.basis.len();
        if !self.free.is_empty() || active[0].len() != n {
            return Ok(None);
        }
        let columns = rounding::upper_triangle(n)
            .zip(&self.columns)
            .map(|((i, j), column)| {
                let weight = rounding::weight(i, j);
                let (powers, c) = column.first_key_value()?;
                (column.len() == 1 && c == &rational(weight)).then(|| (powers.clone(), weight))
            })
            .collect::<Option<Vec<_>>>();
        let Some(projection) = columns.and_then(|columns| Projection::new(columns, &self.target))
        else {
            return Ok(None);
        };
        let rough = reconstruct(origin, directions, candidate, work)?;
        let max_bits = self.options.max_denominator.ilog2();
        Ok(projection
            .recover(self.variables, &gram.basis, &rough, max_bits, work)?
            .map(|certificate| Solution {
                grams: vec![certificate],
                free: Vec::new(),
            }))
    }

    fn reserve_columns(&self, extra: usize) -> Result<(), SosError> {
        if self.columns.len() + extra > self.options.max_columns {
            return Err(SosError::ColumnLimit(self.options.max_columns));
        }
        Ok(())
    }

    fn eliminate(&self, work: &mut Work) -> Result<Option<AffineCone>, SosError> {
        let count = self.columns.len();
        let mut rows = BTreeMap::new();
        for (j, column) in self
            .columns
            .iter()
            .enumerate()
            .chain(std::iter::once((count, &self.target)))
        {
            for (powers, value) in column {
                check_bits(value)?;
                let row = match rows.entry(powers) {
                    std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
                    std::collections::btree_map::Entry::Vacant(entry) => {
                        work.charge(count + 1)?;
                        entry.insert(vec![Q::zero(); count + 1])
                    }
                };
                row[j] = value.clone();
            }
        }
        let mut rows: Vec<_> = rows.into_values().collect();
        let mut pinned = BTreeSet::new();
        loop {
            let Some(affine) = reduce(&mut rows, count, work)? else {
                return Ok(None);
            };
            let mut active = Vec::new();
            let before = pinned.len();
            for gram in &self.grams {
                let mut retained = Vec::new();
                for i in 0..gram.basis.len() {
                    let diagonal = gram.index(i, i);
                    let fixed = affine.directions.iter().all(|d| d[diagonal].is_zero());
                    if fixed && affine.origin[diagonal].is_negative() {
                        return Ok(None);
                    }
                    if !fixed || !affine.origin[diagonal].is_zero() {
                        retained.push(i);
                        continue;
                    }
                    // A zero diagonal of a PSD matrix forces its entire row to vanish.
                    for j in 0..gram.basis.len() {
                        let index = gram.index(i.min(j), i.max(j));
                        let varies = affine.directions.iter().any(|d| !d[index].is_zero());
                        if !varies && !affine.origin[index].is_zero() {
                            return Ok(None);
                        }
                        if varies && pinned.insert(index) {
                            work.charge(count + 1)?;
                            let mut row = vec![Q::zero(); count + 1];
                            row[index] = Q::one();
                            rows.push(row);
                        }
                    }
                }
                active.push(retained);
            }
            if before == pinned.len() {
                return Ok(Some(AffineCone { affine, active }));
            }
        }
    }

    fn certify(&self, coordinates: &[Q], work: &mut Work) -> Result<Option<Solution>, SosError> {
        let mut grams = Vec::with_capacity(self.grams.len());
        for gram in &self.grams {
            let Some(certificate) = rounding::factor(
                self.variables,
                &gram.basis,
                &coordinates[gram.coordinates()],
                work,
            )?
            else {
                return Ok(None);
            };
            grams.push(certificate);
        }
        let free = self
            .free
            .iter()
            .map(|(basis, range)| {
                let terms = basis
                    .iter()
                    .cloned()
                    .zip(coordinates[range.clone()].iter().cloned())
                    .collect();
                polynomial_from_terms(self.variables, terms)
            })
            .collect();
        Ok(Some(Solution { grams, free }))
    }
}

pub(super) struct Solution {
    grams: Vec<SosCertificate>,
    free: Vec<Polynomial>,
}

impl Solution {
    pub(super) fn into_parts(self) -> (Vec<SosCertificate>, Vec<Polynomial>) {
        (self.grams, self.free)
    }
}

impl Gram {
    fn index(&self, i: usize, j: usize) -> usize {
        let n = self.basis.len();
        assert!(i <= j && j < n);
        self.start + i * (2 * n - i + 1) / 2 + j - i
    }

    fn coordinates(&self) -> Range<usize> {
        let n = self.basis.len();
        self.start..self.start + n * (n + 1) / 2
    }
}

pub(super) fn shift(factor: &Terms, offset: &[u32]) -> Terms {
    factor
        .iter()
        .map(|(powers, c)| (add_powers(powers, offset), c.clone()))
        .collect()
}

struct AffineCone {
    affine: Affine,
    active: Vec<Vec<usize>>,
}

struct Affine {
    origin: Vec<Q>,
    directions: Vec<Vec<Q>>,
}

fn reduce(rows: &mut [Vec<Q>], n: usize, work: &mut Work) -> Result<Option<Affine>, SosError> {
    let mut pivot_columns = Vec::new();
    for column in 0..n {
        let i = pivot_columns.len();
        let Some(j) = (i..rows.len()).find(|&j| !rows[j][column].is_zero()) else {
            continue;
        };
        rows.swap(i, j);
        let divisor = rows[i][column].clone();
        work.charge(n + 1 - column)?;
        for value in &mut rows[i][column..] {
            *value /= &divisor;
            check_bits(value)?;
        }
        let pivot = rows[i].clone();
        for (j, row) in rows.iter_mut().enumerate() {
            if j == i || row[column].is_zero() {
                continue;
            }
            let factor = std::mem::take(&mut row[column]);
            work.charge(n - column)?;
            for (entry, coefficient) in row[column + 1..].iter_mut().zip(&pivot[column + 1..]) {
                *entry -= coefficient * &factor;
                check_bits(entry)?;
            }
        }
        pivot_columns.push(column);
    }
    if rows[pivot_columns.len()..]
        .iter()
        .any(|row| !row[n].is_zero())
    {
        return Ok(None);
    }
    let mut origin = vec![Q::zero(); n];
    for (row, &column) in rows.iter().zip(&pivot_columns) {
        origin[column] = row[n].clone();
    }
    let directions = (0..n)
        .filter(|c| pivot_columns.binary_search(c).is_err())
        .map(|free| {
            let mut direction = vec![Q::zero(); n];
            direction[free] = Q::one();
            for (row, &column) in rows.iter().zip(&pivot_columns) {
                direction[column] = -&row[free];
            }
            direction
        })
        .collect();
    Ok(Some(Affine { origin, directions }))
}

type NumericalCone = (Vec<usize>, Vec<f64>, Vec<Vec<f64>>);

fn numerical_cone(
    grams: &[Gram],
    active: &[Vec<usize>],
    origin: &[Q],
    directions: &[&Vec<Q>],
) -> Result<NumericalCone, SosError> {
    let mut sizes = Vec::new();
    let mut constant = Vec::new();
    let mut numeric = vec![Vec::new(); directions.len()];
    for (gram, retained) in grams.iter().zip(active) {
        if retained.is_empty() {
            continue;
        }
        sizes.push(retained.len());
        let entries: Vec<_> = retained
            .iter()
            .flat_map(|&i| {
                retained
                    .iter()
                    .map(move |&j| gram.index(i.min(j), i.max(j)))
            })
            .collect();
        let magnitude = std::iter::once(origin)
            .chain(directions.iter().map(|d| d.as_slice()))
            .flat_map(|column| entries.iter().map(|&index| column[index].abs()))
            .max()
            .expect("retained entries");
        assert!(!magnitude.is_zero());
        let convert = |c: &[Q]| {
            entries
                .iter()
                .map(|&index| {
                    let value = &c[index] / &magnitude;
                    value
                        .to_f64()
                        .filter(|f| f.is_finite() && (*f != 0.0 || value.is_zero()))
                        .ok_or(SosError::NumericalRange)
                })
                .collect::<Result<Vec<_>, _>>()
        };
        constant.extend(convert(origin)?);
        for (numeric_direction, direction) in numeric.iter_mut().zip(directions) {
            numeric_direction.extend(convert(direction)?);
        }
    }
    Ok((sizes, constant, numeric))
}

fn reconstruct(
    origin: &[Q],
    directions: &[&Vec<Q>],
    parameters: &[Q],
    work: &mut Work,
) -> Result<Vec<Q>, SosError> {
    let mut coordinates = origin.to_vec();
    for (direction, value) in directions.iter().zip(parameters) {
        if value.is_zero() {
            continue;
        }
        work.charge(direction.len())?;
        for (entry, part) in coordinates.iter_mut().zip(*direction) {
            *entry += part * value;
            check_bits(entry)?;
        }
    }
    Ok(coordinates)
}

fn round_rational(value: &Q, bound: u32) -> Q {
    use num_bigint::BigInt;
    let bound = BigInt::from(bound);
    if value.denom() <= &bound {
        return value.clone();
    }
    let (mut n, mut d) = (value.numer().abs(), value.denom().clone());
    let (mut p0, mut q0, mut p1, mut q1) =
        (BigInt::zero(), BigInt::one(), BigInt::one(), BigInt::zero());
    loop {
        let quotient = &n / &d;
        let next_q = &q0 + &quotient * &q1;
        if next_q > bound {
            break;
        }
        (p0, p1) = (p1.clone(), p0 + &quotient * p1);
        (q0, q1) = (q1, next_q);
        (n, d) = (d.clone(), n % d);
    }
    let k = (&bound - &q0) / &q1;
    let a = Q::new(p0 + &k * &p1, q0 + &k * &q1);
    let b = Q::new(p1, q1);
    let positive = value.abs();
    let rounded = if (&b - &positive).abs() <= (&a - &positive).abs() {
        b
    } else {
        a
    };
    if value.is_negative() {
        -rounded
    } else {
        rounded
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounds_to_nearest_fraction_with_bounded_denominator() {
        let value = Q::from_float(-0.334).unwrap();
        assert_eq!(round_rational(&value, 2), Q::new((-1).into(), 2.into()));
        assert_eq!(round_rational(&value, 16), Q::new((-1).into(), 3.into()));
    }
}
