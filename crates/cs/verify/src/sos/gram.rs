use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use symrs::math::solving::real_geometry::GeometryError;
use symrs::{Polynomial, Symbol};

use crate::polynomial::{ExpansionError, Work};

use super::affine::{Affine, reduce, round_rational};
use super::basis::{Terms, add_powers, polynomial_from_terms, rational};
use super::rounding::{self, Projection};
use super::sparsity::{Blocks, Multiplier, SosSparsity};
use super::{SosCertificate, SosError, SosOptions, sdp};

type Q = BigRational;

pub(super) struct Problem<'a> {
    variables: &'a [Symbol],
    options: SosOptions,
    target: Terms,
    columns: Vec<Terms>,
    free: Vec<(Vec<Vec<u32>>, Range<usize>)>,
    grams: Vec<Gram>,
    hermitian_pairs: Vec<(usize, usize)>,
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
            hermitian_pairs: Vec::new(),
        }
    }

    pub(super) fn with_hermitian_pairs(mut self, pairs: Vec<(usize, usize)>) -> Self {
        self.hermitian_pairs = pairs;
        self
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
        self.reserve_columns(super::gram_columns(n)?)?;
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

    /// A sparse attempt has a separate work budget, including replay. Failure
    /// must leave the full symmetry-reduced problem and its budget intact.
    pub(super) fn solve_weighted<T>(
        mut self,
        mut multipliers: Vec<Multiplier>,
        work: &mut Work,
        verify: impl Fn(Solution, &mut Work) -> Result<T, SosError>,
    ) -> Result<Option<T>, SosError> {
        let free = self.columns.len();
        if free == 0 && multipliers.len() > 1 {
            super::sparsity::prune_diagonals(&self.target, &mut multipliers, work)?;
        }
        let blocks = match self.options.sparsity {
            SosSparsity::Auto => {
                let mut previous = Vec::new();
                for step in [SosSparsity::Chordal, SosSparsity::Components] {
                    let pattern = step.blocks_with_hermitian_pairs(
                        &self.target,
                        &self.columns,
                        &multipliers,
                        &self.hermitian_pairs,
                        self.options.max_columns - free,
                        &mut self.options.work(),
                    );
                    let blocks = match pattern {
                        Ok(blocks) => blocks,
                        // Overlapping cliques can require more columns than their union.
                        Err(SosError::ColumnLimit(_)) => continue,
                        Err(SosError::Expansion(ExpansionError::Limit(_))) => break,
                        Err(error) => return Err(error),
                    };
                    if blocks == previous || blocks.iter().all(|group| group.len() <= 1) {
                        break;
                    }
                    let mut budget = self.options.work();
                    let attempt = self
                        .solve_blocks(&multipliers, &blocks, &mut budget)
                        .and_then(|solution| solution.map(|s| verify(s, &mut budget)).transpose());
                    match attempt {
                        Ok(Some(certificate)) => return Ok(Some(certificate)),
                        Ok(None)
                        | Err(
                            SosError::NumericalRange
                            | SosError::Expansion(ExpansionError::Limit(_))
                            | SosError::Gram(GeometryError::ResourceLimit { .. }),
                        ) => {}
                        Err(error) => return Err(error),
                    }
                    previous = blocks;
                }
                super::sparsity::sign_blocks(
                    &self.target,
                    &self.columns[..free],
                    &multipliers,
                    work,
                )?
            }
            mode => mode.blocks_with_hermitian_pairs(
                &self.target,
                &self.columns[..free],
                &multipliers,
                &self.hermitian_pairs,
                self.options.max_columns - free,
                work,
            )?,
        };
        self.solve_blocks(&multipliers, &blocks, work)?
            .map(|s| verify(s, work))
            .transpose()
    }

    fn solve_blocks(
        &mut self,
        multipliers: &[Multiplier],
        blocks: &[Blocks],
        work: &mut Work,
    ) -> Result<Option<Solution>, SosError> {
        // Previous blocks extend the support graph but are not part of this cone.
        self.columns
            .truncate(self.free.last().map_or(0, |(_, range)| range.end));
        self.grams.clear();
        for (m, group) in multipliers.iter().zip(blocks) {
            for block in group {
                let basis = block.iter().map(|&i| m.basis[i].clone()).collect();
                self.add_gram(basis, |p, _| Ok(shift(&m.factor, p)), work)?;
            }
        }
        let Some(Solution { grams, free }) = self.solve(work)? else {
            return Ok(None);
        };
        // Each clique contributes independent weighted squares. Shared vertices
        // already match through the global affine coefficient equations.
        let mut pieces = grams.into_iter();
        let grams = multipliers
            .iter()
            .zip(blocks)
            .map(|(m, group)| {
                let squares = pieces
                    .by_ref()
                    .take(group.len())
                    .flat_map(SosCertificate::into_weighted_squares)
                    .collect();
                SosCertificate::from_weighted_squares(m.basis.len(), squares)
            })
            .collect::<Result<_, _>>()?;
        Ok(Some(Solution { grams, free }))
    }

    // An extreme ray supported on one Gram diagonal is exact even when the
    // feasible face has no interior. Affine elimination need not choose it as
    // the origin, and a nearby numerical iterate need not round back onto it.
    fn diagonal_witness(&self, work: &mut Work) -> Result<Option<Solution>, SosError> {
        let Some((power, coefficient)) = self.target.first_key_value() else {
            return Ok(None);
        };
        for gram in &self.grams {
            for i in 0..gram.basis.len() {
                work.charge(1)?;
                let diagonal = gram.index(i, i);
                let column = &self.columns[diagonal];
                if column.len() != self.target.len() {
                    continue;
                }
                let Some(scale) = column.get(power) else {
                    continue;
                };
                let weight = coefficient / scale;
                if !weight.is_positive() {
                    continue;
                }
                work.charge(column.len())?;
                if self
                    .target
                    .iter()
                    .zip(column)
                    .all(|((p, a), (q, b))| p == q && *a == b * &weight)
                {
                    let mut coordinates = vec![Q::zero(); self.columns.len()];
                    coordinates[diagonal] = weight;
                    return self.certify(&coordinates, work);
                }
            }
        }
        Ok(None)
    }

    pub(super) fn solve(&self, work: &mut Work) -> Result<Option<Solution>, SosError> {
        if let Some(solution) = self.diagonal_witness(work)? {
            return Ok(Some(solution));
        }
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
        )?
        else {
            return Ok(None);
        };
        assert_eq!(candidate.len(), directions.len());
        let Some(candidate): Option<Vec<_>> = candidate.into_iter().map(Q::from_float).collect()
        else {
            return Ok(None);
        };
        // The extra projection search must not consume the singular-recovery budget.
        match self.project_gram(
            &active,
            &affine.origin,
            &directions,
            &candidate,
            &mut self.options.work(),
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
            symrs_core::check_cancelled()?;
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
    fn project_gram(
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
        let Some(columns) = columns else {
            return Ok(None);
        };
        let Some(projection) = Projection::new(columns, &self.target)? else {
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
        let count = self
            .columns
            .len()
            .checked_add(extra)
            .ok_or(SosError::AllocationLimit)?;
        if count > self.options.max_columns {
            return Err(SosError::ColumnLimit(self.options.max_columns));
        }
        super::check_workspace::<Terms>(count, 1)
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
            symrs_core::check_cancelled()?;
            for (powers, value) in column {
                work.check_coefficient(value)?;
                let next_row = rows.len() + 1;
                let row = match rows.entry(powers) {
                    std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
                    std::collections::btree_map::Entry::Vacant(entry) => {
                        work.charge(count + 1)?;
                        super::check_workspace::<Q>(next_row, count + 1)?;
                        entry.insert(vec![Q::zero(); count + 1])
                    }
                };
                row[j] = value.clone();
            }
        }
        let mut rows: Vec<_> = rows.into_values().collect();
        let mut pinned = BTreeSet::new();
        loop {
            let Some(affine) = reduce(&rows, count, work)? else {
                return Ok(None);
            };
            let mut active = Vec::new();
            let before = pinned.len();
            for gram in &self.grams {
                symrs_core::check_cancelled()?;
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
                            super::check_workspace::<Q>(rows.len() + 1, count + 1)?;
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
            symrs_core::check_cancelled()?;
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
            .collect::<Result<_, _>>()?;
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
        symrs_core::check_cancelled()?;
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
                    if c[index].is_zero() {
                        return Ok(0.0);
                    }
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
            symrs_core::check_cancelled()?;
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
            if part.is_zero() {
                continue;
            }
            *entry += part * value;
            work.check_coefficient(entry)?;
        }
    }
    Ok(coordinates)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_cubic_term_requires_wider_gram_support() {
        use crate::sos::{decompose_sos, new_work, newton, terms_in};
        use symrs::parse_expr;

        // Three distinct real zeros force every square at y=0 to be a
        // multiple of this cubic. The x³ coefficient cancels, so both
        // missing products (1,x³), (x,x²) are required in the Gram form.
        for extra in ["", " + y^2"] {
            let expr = parse_expr(&format!("(1 + x - 12*x^2 + 12*x^3)^2{extra}")).unwrap();
            let p = Polynomial::from_expr(&expr).unwrap();
            let variables = p.variables();
            let target = terms_in(&p, variables);
            let basis = newton(&target, 13, &mut new_work()).unwrap();
            let factor = Terms::from([(vec![0; variables.len()], Q::one())]);
            let multipliers = [Multiplier { basis, factor }];
            let first = SosSparsity::Chordal
                .blocks(&target, &[], &multipliers, 13, &mut new_work())
                .unwrap();
            assert_eq!(first[0].iter().map(Vec::len).max(), Some(3));
            let options = SosOptions::new(13, 80, 65_536);
            let mut problem = Problem::new(variables, target, options);
            assert!(
                problem
                    .solve_blocks(&multipliers, &first, &mut new_work())
                    .unwrap()
                    .is_none()
            );
            // With y, the 5-by-5 dense block would exceed the 13-column cap.
            let certificate = decompose_sos(&p, options).unwrap().unwrap();
            assert!(certificate.verify(&p).unwrap());
        }
    }
}
