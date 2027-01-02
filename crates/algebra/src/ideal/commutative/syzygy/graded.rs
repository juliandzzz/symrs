//! Homology of the tensor of a graded resolution with the residue field.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::marker::PhantomData;

use crate::Polynomial;
use crate::linear::exact_field::{self, FieldContext, FieldError};
use crate::linear::normal_forms::DenseMatrix;

use super::super::error::CommutativeAlgebraError;
use super::budget::Work;
use super::field::Field;

/// Minimal graded Betti numbers βᵢⱼ of a polynomial-ring quotient.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GradedBettiTable {
    entries: Vec<BTreeMap<u64, usize>>,
}

impl GradedBettiTable {
    /// βᵢⱼ; degrees absent from the table have Betti number zero.
    pub fn get(&self, homological_degree: usize, internal_degree: u64) -> usize {
        self.column(homological_degree)
            .and_then(|column| column.get(&internal_degree).copied())
            .unwrap_or(0)
    }

    /// Nonzero entries grouped by internal degree at a fixed homological degree.
    pub fn column(&self, homological_degree: usize) -> Option<&BTreeMap<u64, usize>> {
        self.entries.get(homological_degree)
    }

    /// Largest homological degree with a nonzero entry; `None` for the zero quotient.
    pub fn projective_dimension(&self) -> Option<usize> {
        self.entries.len().checked_sub(1)
    }

    pub(super) fn build<'a, F: Field>(
        shifts: &[Vec<u64>],
        matrices: impl Iterator<Item = &'a [Vec<Polynomial>]>,
        work: &mut Work,
    ) -> Result<Self, CommutativeAlgebraError> {
        let blocks: Vec<_> = shifts.iter().map(|row| group_by_degree(row)).collect();
        let mut entries: Vec<BTreeMap<_, _>> = blocks
            .iter()
            .map(|by_degree| {
                by_degree
                    .iter()
                    .map(|(&degree, indices)| (degree, indices.len()))
                    .collect()
            })
            .collect();
        // Over the residue field, βᵢⱼ = dim (Fᵢ ⊗ k)ⱼ - rank (dᵢ ⊗ k)ⱼ - rank (dᵢ₊₁ ⊗ k)ⱼ.
        for (i, (matrix, adjacent)) in matrices.zip(blocks.windows(2)).enumerate() {
            for (&degree, columns) in &adjacent[1] {
                if let Some(rows) = adjacent[0].get(&degree) {
                    let rank = constant_rank::<F>(matrix, rows, columns, work)?;
                    subtract_rank(&mut entries[i], degree, rank)?;
                    subtract_rank(&mut entries[i + 1], degree, rank)?;
                }
            }
        }
        for column in &mut entries {
            column.retain(|_, rank| *rank != 0);
        }
        entries.truncate(
            entries
                .iter()
                .rposition(|column| !column.is_empty())
                .map_or(0, |i| i + 1),
        );
        Ok(Self { entries })
    }
}

fn group_by_degree(shifts: &[u64]) -> BTreeMap<u64, Vec<usize>> {
    let mut blocks: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
    for (index, &degree) in shifts.iter().enumerate() {
        blocks.entry(degree).or_default().push(index);
    }
    blocks
}

fn subtract_rank(
    column: &mut BTreeMap<u64, usize>,
    degree: u64,
    rank: usize,
) -> Result<(), CommutativeAlgebraError> {
    let value = column
        .get_mut(&degree)
        .expect("adjacent degree blocks are present");
    *value = value
        .checked_sub(rank)
        .ok_or(CommutativeAlgebraError::Invariant(
            "constant differential ranks exceed free rank",
        ))?;
    Ok(())
}

fn constant_rank<F: Field>(
    matrix: &[Vec<Polynomial>],
    rows: &[usize],
    columns: &[usize],
    work: &mut Work,
) -> Result<usize, CommutativeAlgebraError> {
    let count = rows.len().saturating_mul(columns.len());
    work.charge(count)?;
    let mut entries = Vec::new();
    entries.try_reserve_exact(count).map_err(|_| {
        CommutativeAlgebraError::Invariant("constant block exceeds addressable storage")
    })?;
    for &row in rows {
        symrs_core::check_cancelled()?;
        for &column in columns {
            // Within one homogeneous degree block, nonzero entries are constants.
            let entry = &matrix[column][row];
            let value = F::constant(entry);
            if !entry.is_zero() {
                F::check(&value, work)?;
            }
            entries.push(value);
        }
    }
    let block = DenseMatrix::new(rows.len(), columns.len(), entries)
        .map_err(|_| CommutativeAlgebraError::Invariant("invalid constant block shape"))?;
    let field = GradedField::<F> {
        work: RefCell::new(work),
        field: PhantomData,
    };
    exact_field::rank_with(&field, &block).map_err(|error| match error {
        FieldError::Cancelled(e) => e.into(),
        FieldError::Arithmetic(e) => e,
        FieldError::NonUnit => CommutativeAlgebraError::Invariant("noninvertible constant pivot"),
        FieldError::Shape(_) => CommutativeAlgebraError::Invariant("invalid constant block shape"),
    })
}

// FieldContext shares a single cumulative budget across all scalar callbacks.
struct GradedField<'a, F> {
    work: RefCell<&'a mut Work>,
    field: PhantomData<F>,
}

impl<F: Field> FieldContext<F::Element> for GradedField<'_, F> {
    type Error = CommutativeAlgebraError;

    fn zero(&self) -> F::Element {
        F::zero()
    }
    fn one(&self) -> F::Element {
        F::one()
    }
    fn is_zero(&self, x: &F::Element) -> bool {
        F::is_zero(x)
    }
    fn try_is_zero(&self, x: &F::Element) -> Result<bool, Self::Error> {
        self.work.borrow_mut().charge(1)?;
        Ok(F::is_zero(x))
    }
    fn neg(&self, x: &F::Element) -> F::Element {
        -x.clone()
    }

    fn sub(&self, x: &F::Element, y: &F::Element) -> Result<F::Element, Self::Error> {
        let mut difference = x.clone();
        F::accumulate(&mut difference, -y.clone(), &mut self.work.borrow_mut())?;
        Ok(difference)
    }
    fn mul(&self, x: &F::Element, y: &F::Element) -> Result<F::Element, Self::Error> {
        let mut work = self.work.borrow_mut();
        let product = F::product(x, y, &mut work)?;
        F::check(&product, &mut work)?;
        Ok(product)
    }
    fn try_inv(&self, x: &F::Element) -> Option<F::Element> {
        self.try_inverse(x).ok().flatten()
    }
    fn try_inverse(&self, x: &F::Element) -> Result<Option<F::Element>, Self::Error> {
        if F::is_zero(x) {
            return Ok(None);
        }
        let mut work = self.work.borrow_mut();
        let inverse = F::quotient(&F::one(), x, &mut work)?;
        F::check(&inverse, &mut work)?;
        Ok(Some(inverse))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Expr, ideal::commutative::SyzygyLimits};

    #[test]
    fn rank_elimination_checks_intermediate_coefficients() {
        let three = Polynomial::from_expr(&Expr::integer(3)).unwrap();
        let matrix = [
            vec![Polynomial::one(), three.clone()],
            vec![three, Polynomial::one()],
        ];
        let limits = SyzygyLimits::default().with_max_coefficient_bits(3);
        let rank = |limits| {
            constant_rank::<crate::RationalField>(&matrix, &[0, 1], &[0, 1], &mut Work::new(limits))
        };
        assert!(matches!(
            rank(limits),
            Err(CommutativeAlgebraError::Limit {
                resource: "syzygy coefficient bits",
                limit: 3
            })
        ));
        assert_eq!(rank(limits.with_max_coefficient_bits(4)), Ok(2));
    }

    #[test]
    fn degree_zero_blocks_use_entire_parameter_polynomials() {
        let [t, u] = ["t", "u"].map(|s| Polynomial::from_expr(&Expr::symbol(s)).unwrap());
        let a = &t + &u;
        let b = &t - &u;
        let rank = |matrix: &[Vec<Polynomial>]| {
            constant_rank::<crate::RationalFunctionField>(
                matrix,
                &[0, 1],
                &[0, 1],
                &mut Work::new(SyzygyLimits::default()),
            )
            .unwrap()
        };
        // Both t+u and t−u have leading coefficient one; their difference is a unit of Q(t,u).
        assert_eq!(
            rank(&[
                vec![a.clone(), Polynomial::one()],
                vec![b.clone(), Polynomial::one()]
            ]),
            2
        );
        assert_eq!(
            rank(&[
                vec![a.clone(), b.clone()],
                vec![a.mul(&t).unwrap(), b.mul(&t).unwrap()]
            ]),
            1
        );
    }
}
