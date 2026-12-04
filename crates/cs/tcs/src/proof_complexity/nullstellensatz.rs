use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::{Monomial, Polynomial};
use symrs_core::Symbol;

use crate::{TcsError, TcsLimits};

use super::algebra::{
    AlgebraWork, MonomialKind, SIZE_OVERFLOW, ideal_combination, monomial_basis, monomial_count,
    polynomial_degree, positions, search_cost, sum_size, zero_matrix,
};

/// Rational polynomial cofactors for `sum_i cofactors[i] * axioms[i] = 1`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NullstellensatzCertificate {
    cofactors: Vec<Polynomial>,
}

impl NullstellensatzCertificate {
    /// Assembles a candidate; call [`Self::verify`] to check the identity.
    pub fn new(cofactors: Vec<Polynomial>) -> Self {
        Self { cofactors }
    }

    /// Obtains the cofactors in the same order as the input axioms.
    pub fn cofactors(&self) -> &[Polynomial] {
        &self.cofactors
    }

    /// Checks the identity and the total-degree bound on each nonzero summand.
    ///
    /// # Errors
    /// Returns an error for an invalid ring, malformed input or resource exhaustion.
    pub fn verify(
        &self,
        variables: &[Symbol],
        axioms: &[Polynomial],
        max_degree: u32,
        limits: TcsLimits,
    ) -> Result<bool, TcsError> {
        let mut work = AlgebraWork::new(limits);
        work.ring(variables)?;
        let sum = ideal_combination(
            Some(variables),
            axioms,
            &self.cofactors,
            max_degree,
            &mut work,
        )?;
        match sum {
            Some(poly) => work.equal(&poly, &Polynomial::one()),
            None => Ok(false),
        }
    }
}

/// Searches for a Nullstellensatz refutation over Q by exact Macaulay elimination.
///
/// `variables` are the sorted, distinct symbols of the ring. Columns are all
/// monomial multiples of nonzero axioms with total degree at most `max_degree`.
/// `None` means no certificate exists within that bound, not that the equations
/// have a solution. Cofactors of zero or too-high-degree axioms are zero.
///
/// # Errors
/// Returns an error for an invalid ring, malformed input or resource exhaustion.
pub fn search_nullstellensatz(
    variables: &[Symbol],
    axioms: &[Polynomial],
    max_degree: u32,
    limits: TcsLimits,
) -> Result<Option<NullstellensatzCertificate>, TcsError> {
    let mut work = AlgebraWork::new(limits);
    work.ring(variables)?;
    work.states(axioms.len())?;
    work.charge(&[axioms.len()])?;
    let mut groups = Vec::new();
    let mut columns = 0;
    for (index, axiom) in axioms.iter().enumerate() {
        work.polynomial(axiom, Some(variables))?;
        let degree = polynomial_degree(axiom)?;
        if !axiom.is_zero() && degree <= u64::from(max_degree) {
            let bound = max_degree - degree as u32;
            let count = monomial_count(MonomialKind::Ordinary, variables.len(), bound, &mut work)?;
            columns = sum_size(columns, count)?;
            work.states(columns)?;
            groups.push(ColumnGroup {
                index,
                bound,
                count,
            });
        }
    }
    if groups.is_empty() {
        return Ok(None);
    }

    let row_count = monomial_count(
        MonomialKind::Ordinary,
        variables.len(),
        max_degree,
        &mut work,
    )?;
    let augmented = sum_size(columns, 1)?;
    work.matrix(row_count, augmented)?;
    work.charge(&[row_count, augmented, row_count.min(columns)])?;
    let rows = monomial_basis(
        MonomialKind::Ordinary,
        variables.len(),
        max_degree,
        row_count,
        &mut work,
    )?;
    let mut matrix = zero_matrix(row_count, augmented, &mut work)?;
    matrix[0][columns] = BigRational::one();
    let multipliers = fill_columns(&mut matrix, &rows, variables, axioms, &groups, &mut work)?;
    let Some(solution) = solve_columns(&mut matrix, columns) else {
        return Ok(None);
    };

    let mut coefficients = solution.into_iter();
    let mut cofactors = vec![Polynomial::zero(); axioms.len()];
    for (group, monomials) in groups.into_iter().zip(multipliers) {
        let terms = monomials
            .into_iter()
            .zip(coefficients.by_ref().take(group.count))
            .filter(|(_, coeff)| !coeff.is_zero())
            .collect();
        cofactors[group.index] = Polynomial {
            variables: variables.to_vec(),
            terms,
        };
    }
    Ok(Some(NullstellensatzCertificate { cofactors }))
}

struct ColumnGroup {
    index: usize,
    bound: u32,
    count: usize,
}

fn fill_columns(
    matrix: &mut [Vec<BigRational>],
    rows: &[Monomial],
    variables: &[Symbol],
    axioms: &[Polynomial],
    groups: &[ColumnGroup],
    work: &mut AlgebraWork,
) -> Result<Vec<Vec<Monomial>>, TcsError> {
    let mut multipliers = Vec::with_capacity(groups.len());
    let mut column = 0;
    for group in groups {
        let axiom = &axioms[group.index];
        work.charge(&[
            group.count,
            axiom.term_count(),
            variables.len().max(1),
            search_cost(rows.len()),
        ])?;
        let positions = positions(axiom, variables);
        let monomials = monomial_basis(
            MonomialKind::Ordinary,
            variables.len(),
            group.bound,
            group.count,
            work,
        )?;
        let mut key = vec![0; variables.len()];
        for multiplier in &monomials {
            for (powers, coefficient) in axiom {
                key.copy_from_slice(&multiplier.0);
                for (&position, &exponent) in positions.iter().zip(powers) {
                    key[position] = key[position].checked_add(exponent).ok_or(SIZE_OVERFLOW)?;
                }
                let row = rows
                    .binary_search_by(|m| m.0.as_ref().cmp(&key))
                    .expect("a bounded monomial belongs to the complete row basis");
                matrix[row][column] = coefficient.clone();
            }
            column += 1;
        }
        multipliers.push(monomials);
    }
    Ok(multipliers)
}

fn solve_columns(matrix: &mut [Vec<BigRational>], columns: usize) -> Option<Vec<BigRational>> {
    let mut pivots = Vec::with_capacity(matrix.len().min(columns));
    for column in 0..columns {
        let rank = pivots.len();
        let Some(pivot) = (rank..matrix.len()).find(|&r| !matrix[r][column].is_zero()) else {
            continue;
        };
        matrix.swap(rank, pivot);
        let (above, tail) = matrix.split_at_mut(rank);
        let (basis, below) = tail.split_first_mut().expect("existing pivot row");
        let divisor = basis[column].clone();
        for entry in &mut basis[column..] {
            *entry /= &divisor;
        }
        for row in above.iter_mut().chain(below) {
            let factor = row[column].clone();
            if !factor.is_zero() {
                for (entry, coeff) in row[column..].iter_mut().zip(&basis[column..]) {
                    *entry -= &factor * coeff;
                }
            }
        }
        pivots.push(column);
    }
    if matrix[pivots.len()..].iter().any(|r| !r[columns].is_zero()) {
        return None;
    }
    let mut solution = vec![BigRational::zero(); columns];
    for (row, column) in pivots.into_iter().enumerate() {
        solution[column] = matrix[row][columns].clone();
    }
    Some(solution)
}
