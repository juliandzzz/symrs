//! Sparse columns of the homogeneous symmetry constraints for one degree.

use std::collections::BTreeMap;

use num_rational::BigRational;
use num_traits::One;
use symrs_algebra::linear::CanonicalField;
use symrs_algebra::linear::online_basis::{OnlineBasis, PivotDirection};

use super::polynomial::{monomials, substitute};
use super::{ConstraintAction, Hamiltonian, KpError, decode_vector};

pub(super) type Row = BTreeMap<usize, BigRational>;

pub(super) fn solve_degree(
    momentum_dim: usize,
    bands: usize,
    degree: usize,
    actions: &[ConstraintAction<'_>],
) -> Result<Vec<Hamiltonian>, KpError> {
    let monomials: Vec<_> = monomials(momentum_dim, degree).collect();
    let positions: BTreeMap<_, _> = monomials
        .iter()
        .enumerate()
        .map(|(index, powers)| (powers.as_slice(), index))
        .collect();
    let coordinates = bands * bands;
    let mut basis = OnlineBasis::new(
        CanonicalField::<BigRational>::new(),
        PivotDirection::Ascending,
    );
    let mut independent = Vec::new();
    let mut solutions = Vec::new();
    for (source, powers) in monomials.iter().enumerate() {
        let offset = source * coordinates;
        let columns = constraint_columns(actions, powers, &positions, offset, coordinates)?;
        for (coordinate, column) in columns.into_iter().enumerate() {
            let variable = offset + coordinate;
            // Each dependent column is a free variable in the original monomial order.
            let Some(weights) = basis.insert_with_coordinates(column)? else {
                independent.push(variable);
                continue;
            };
            let mut vector = Row::from([(variable, BigRational::one())]);
            for (index, weight) in weights {
                vector.insert(independent[index], -weight);
            }
            solutions.push(Hamiltonian {
                momentum_dim,
                bands,
                terms: decode_vector(vector, &monomials, bands)?,
            });
        }
    }
    Ok(solutions)
}

// A row is identified by its generator and output monomial/Hermitian coordinate.
type Column = BTreeMap<(usize, usize), BigRational>;

fn constraint_columns(
    actions: &[ConstraintAction<'_>],
    powers: &[usize],
    positions: &BTreeMap<&[usize], usize>,
    offset: usize,
    coordinates: usize,
) -> Result<Vec<Column>, KpError> {
    let mut columns = Vec::new();
    columns
        .try_reserve_exact(coordinates)
        .map_err(|_| KpError::BasisTooLarge)?;
    columns.resize_with(coordinates, Column::new);
    for (generator, action) in actions.iter().enumerate() {
        for (target, row) in action.electronic_rows.iter().enumerate() {
            for (&source, coefficient) in row {
                columns[source].insert((generator, offset + target), coefficient.clone());
            }
        }
        for (image, weight) in substitute(powers, &action.symmetry.momentum) {
            let target = positions[image.as_slice()] * coordinates;
            let coefficient = &action.symmetry.signed_norm * weight;
            for (coordinate, column) in columns.iter_mut().enumerate() {
                *column.entry((generator, target + coordinate)).or_default() -= &coefficient;
            }
        }
    }
    Ok(columns)
}
