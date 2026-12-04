//! Fourier–Motzkin elimination with exact simplex implication tests.

use std::collections::BTreeSet;
use std::iter;

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};

use super::{HPolyhedron, Halfspace, PolyhedronError, PolyhedronLimits, PolyhedronResource, Work};
use crate::math::solving::linear_program::{LinearProgramOutcome, StandardFormLinearProgram};

impl HPolyhedron {
    /// Projects onto `coordinates`, retaining them in the specified order.
    ///
    /// Fourier–Motzkin eliminates omitted coordinates and exact linear
    /// programming removes implied rows between elimination steps.
    ///
    /// # Errors
    /// Returns an error for duplicate or invalid coordinates, or exhausted resource limits.
    pub fn project(
        &self,
        coordinates: &[usize],
        limits: PolyhedronLimits,
    ) -> Result<Self, PolyhedronError> {
        let mut work = Work::new(limits);
        self.check_limits(&work)?;
        let order = coordinate_order(self.dimension(), coordinates)?;
        let mut rows = RowSet::default();
        for row in self.inequalities() {
            let normal = order.iter().map(|&i| row.normal[i].clone()).collect();
            if !rows.insert(Halfspace::new(normal, row.bound.clone()), &mut work)? {
                return Ok(Self::inconsistent(coordinates.len()));
            }
        }
        let mut rows = remove_implied(rows.into_vec(), self.dimension(), &mut work)?;
        for dimension in (coordinates.len()..self.dimension()).rev() {
            let Some(projected) = eliminate(rows, &mut work)? else {
                return Ok(Self::inconsistent(coordinates.len()));
            };
            rows = remove_implied(projected.into_vec(), dimension, &mut work)?;
        }
        Ok(Self::from_valid_rows(coordinates.len(), rows))
    }

    /// Removes redundant inequalities without changing the ambient coordinates.
    ///
    /// # Errors
    /// Returns an error if an exact implication query or its budget fails.
    pub fn remove_redundancy(&self, limits: PolyhedronLimits) -> Result<Self, PolyhedronError> {
        let mut work = Work::new(limits);
        self.check_limits(&work)?;
        let mut rows = RowSet::default();
        for row in self.inequalities() {
            if !rows.insert(row.clone(), &mut work)? {
                return Ok(Self::inconsistent(self.dimension()));
            }
        }
        let inequalities = remove_implied(rows.into_vec(), self.dimension(), &mut work)?;
        Ok(Self::from_valid_rows(self.dimension(), inequalities))
    }
}

fn coordinate_order(
    dimension: usize,
    coordinates: &[usize],
) -> Result<Vec<usize>, PolyhedronError> {
    let mut retained = vec![false; dimension];
    for &coordinate in coordinates {
        match retained.get_mut(coordinate) {
            Some(flag @ false) => *flag = true,
            _ => return Err(PolyhedronError::InvalidCoordinate(coordinate)),
        }
    }
    Ok(coordinates
        .iter()
        .copied()
        .chain((0..dimension).filter(|&i| !retained[i]))
        .collect())
}

fn eliminate(rows: Vec<Halfspace>, work: &mut Work) -> Result<Option<RowSet>, PolyhedronError> {
    let mut positive = Vec::new();
    let mut negative = Vec::new();
    let mut output = RowSet::default();
    for mut row in rows {
        let coefficient = row.normal.pop().expect("coordinate to eliminate");
        if coefficient.is_positive() {
            positive.push((coefficient, row));
        } else if coefficient.is_negative() {
            negative.push((-coefficient, row));
        } else if !output.insert(row, work)? {
            return Ok(None);
        }
    }
    for (p, lhs) in &positive {
        for (n, rhs) in &negative {
            let normal = lhs
                .normal
                .iter()
                .zip(&rhs.normal)
                .map(|(x, y)| n * x + p * y)
                .collect();
            let bound = n * &lhs.bound + p * &rhs.bound;
            if !output.insert(Halfspace::new(normal, bound), work)? {
                return Ok(None);
            }
        }
    }
    Ok(Some(output))
}

#[derive(Default)]
struct RowSet(BTreeSet<Halfspace>);

impl RowSet {
    /// Returns false on an infeasible constant row.
    fn insert(&mut self, mut row: Halfspace, work: &mut Work) -> Result<bool, PolyhedronError> {
        work.charge(row.normal.len() + 1)?;
        let Some(leading) = row.normal.iter().find(|value| !value.is_zero()) else {
            return Ok(!row.bound.is_negative());
        };
        let divisor = leading.abs();
        for value in row.normal.iter_mut().chain(iter::once(&mut row.bound)) {
            work.check_value(value)?;
            *value /= &divisor;
            work.check_value(value)?;
        }
        self.0.insert(row);
        work.check_size(PolyhedronResource::Rows, self.0.len())?;
        Ok(true)
    }

    fn into_vec(self) -> Vec<Halfspace> {
        self.0.into_iter().collect()
    }
}

fn remove_implied(
    mut rows: Vec<Halfspace>,
    dimension: usize,
    work: &mut Work,
) -> Result<Vec<Halfspace>, PolyhedronError> {
    let mut index = rows.len();
    while index != 0 {
        index -= 1;
        if implied(&rows, index, dimension, work)? {
            rows.remove(index);
        }
    }
    Ok(rows)
}

fn implied(
    rows: &[Halfspace],
    candidate: usize,
    dimension: usize,
    work: &mut Work,
) -> Result<bool, PolyhedronError> {
    let constraint_count = rows.len() - 1;
    if constraint_count == 0 {
        return Ok(false); // A nonconstant inequality cannot hold throughout free space.
    }
    let variables = 2 * dimension + constraint_count;
    work.charge(constraint_count.saturating_mul(variables))?;
    let mut matrix = Vec::with_capacity(constraint_count);
    let mut rhs = Vec::with_capacity(constraint_count);
    // Split free coordinates as x⁺ − x⁻ and add a nonnegative slack per row.
    for (i, row) in rows.iter().enumerate() {
        if i != candidate {
            let mut coefficients = free_coefficients(&row.normal, variables);
            coefficients[2 * dimension + matrix.len()] = BigRational::one();
            matrix.push(coefficients);
            rhs.push(row.bound.clone());
        }
    }
    let row = &rows[candidate];
    let objective = free_coefficients(&row.normal, variables);
    let outcome = StandardFormLinearProgram::new(matrix, rhs, objective)?
        .solve_with_limits(work.linear_program_limits())?;
    Ok(match outcome {
        LinearProgramOutcome::Optimal(certificate) => certificate.objective_value <= row.bound,
        LinearProgramOutcome::Infeasible(_) => true,
        LinearProgramOutcome::Unbounded(_) => false,
    })
}

fn free_coefficients(normal: &[BigRational], variables: usize) -> Vec<BigRational> {
    let mut coefficients = Vec::with_capacity(variables);
    coefficients.extend_from_slice(normal);
    coefficients.extend(normal.iter().map(std::ops::Neg::neg));
    coefficients.resize_with(variables, BigRational::zero);
    coefficients
}
