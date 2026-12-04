use symrs_core::Expr;

use super::{Grassmann, Parity, SuperalgebraError};

/// A square supermatrix acting on a right supermodule of dimension even|odd.
/// Composition uses ordinary matrix order; odd scalar entries anticommute.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SuperMatrix {
    even: usize,
    entries: Vec<Vec<Grassmann>>,
}

impl SuperMatrix {
    pub fn from_rows(even: usize, entries: Vec<Vec<Grassmann>>) -> Result<Self, SuperalgebraError> {
        if even > entries.len() || entries.iter().any(|row| row.len() != entries.len()) {
            return Err(SuperalgebraError::Invalid(
                "supermatrix must be square with a valid parity split",
            ));
        }
        Ok(Self { even, entries })
    }

    pub fn from_expr_rows(even: usize, entries: Vec<Vec<Expr>>) -> Result<Self, SuperalgebraError> {
        let entries = entries
            .iter()
            .map(|row| row.iter().map(Grassmann::from_expr).collect())
            .collect::<Result<_, _>>()?;
        Self::from_rows(even, entries)
    }

    pub fn dimensions(&self) -> (usize, usize) {
        (self.even, self.entries.len() - self.even)
    }

    pub fn entry(&self, row: usize, column: usize) -> Option<&Grassmann> {
        self.entries.get(row)?.get(column)
    }

    pub fn parity(&self) -> Option<Parity> {
        [Parity::Even, Parity::Odd].into_iter().find(|&degree| {
            self.entries.iter().enumerate().all(|(i, row)| {
                row.iter().enumerate().all(|(j, x)| {
                    x.has_parity(
                        degree
                            .combine(self.index_parity(i))
                            .combine(self.index_parity(j)),
                    )
                })
            })
        })
    }

    pub fn multiply(&self, other: &Self) -> Result<Self, SuperalgebraError> {
        self.require_same_shape(other)?;
        let n = self.entries.len();
        let entries = matrix_product(&self.entries, &other.entries, n)?;
        Ok(Self {
            even: self.even,
            entries,
        })
    }

    pub fn supertrace(&self) -> Result<Grassmann, SuperalgebraError> {
        self.entries
            .iter()
            .enumerate()
            .try_fold(Grassmann::default(), |acc, (i, row)| {
                if i < self.even {
                    acc.add(&row[i])
                } else {
                    acc.add(&row[i].neg())
                }
            })
    }

    pub fn supertranspose(&self) -> Result<Self, SuperalgebraError> {
        let degree = self.homogeneous()?;
        let entries = (0..self.entries.len())
            .map(|i| {
                (0..self.entries.len())
                    .map(|j| {
                        let sign = self
                            .index_parity(i)
                            .combine(degree)
                            .commute_sign(self.index_parity(i).combine(self.index_parity(j)));
                        if sign < 0 {
                            self.entries[j][i].neg()
                        } else {
                            self.entries[j][i].clone()
                        }
                    })
                    .collect()
            })
            .collect();
        Ok(Self {
            even: self.even,
            entries,
        })
    }

    pub fn super_bracket(&self, other: &Self) -> Result<Self, SuperalgebraError> {
        let sign = self.homogeneous()?.commute_sign(other.homogeneous()?);
        let left = self.multiply(other)?;
        let right = other.multiply(self)?;
        let entries = left
            .entries
            .iter()
            .zip(&right.entries)
            .map(|(l, r)| {
                l.iter()
                    .zip(r)
                    .map(|(x, y)| if sign < 0 { x.add(y) } else { x.add(&y.neg()) })
                    .collect()
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            even: self.even,
            entries,
        })
    }

    pub fn verify_bracket_trace(&self, other: &Self) -> Result<bool, SuperalgebraError> {
        Ok(self.super_bracket(other)?.supertrace()?.is_zero())
    }

    pub(super) fn block(&self, row: Parity, column: Parity) -> Vec<Vec<Grassmann>> {
        let indices = |p| {
            if p == Parity::Even {
                0..self.even
            } else {
                self.even..self.entries.len()
            }
        };
        indices(row)
            .map(|i| {
                indices(column)
                    .map(|j| self.entries[i][j].clone())
                    .collect()
            })
            .collect()
    }

    fn homogeneous(&self) -> Result<Parity, SuperalgebraError> {
        self.parity().ok_or(SuperalgebraError::Invalid(
            "operation requires a homogeneous supermatrix",
        ))
    }

    fn require_same_shape(&self, other: &Self) -> Result<(), SuperalgebraError> {
        if self.dimensions() != other.dimensions() {
            return Err(SuperalgebraError::Invalid(
                "incompatible supermatrix dimensions",
            ));
        }
        Ok(())
    }

    fn index_parity(&self, i: usize) -> Parity {
        if i < self.even {
            Parity::Even
        } else {
            Parity::Odd
        }
    }
}

pub(super) fn matrix_product(
    left: &[Vec<Grassmann>],
    right: &[Vec<Grassmann>],
    columns: usize,
) -> Result<Vec<Vec<Grassmann>>, SuperalgebraError> {
    left.iter()
        .map(|row| {
            (0..columns)
                .map(|j| {
                    row.iter()
                        .zip(right)
                        .filter(|(a, b)| !a.is_zero() && !b[j].is_zero())
                        .try_fold(Grassmann::default(), |acc, (a, b)| acc.add(&a.mul(&b[j])?))
                })
                .collect()
        })
        .collect()
}
