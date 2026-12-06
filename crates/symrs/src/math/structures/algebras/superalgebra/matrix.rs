use super::{Grassmann, Parity, SuperalgebraError};
use symrs_core::Expr;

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

    fn block(&self, row: Parity, column: Parity) -> Vec<Vec<Grassmann>> {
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

    /// Berezinian through the Schur complement of the odd diagonal block D.
    /// Requires even parity and invertible body for D.
    pub fn berezinian(&self) -> Result<Grassmann, SuperalgebraError> {
        self.schur_berezinian(Parity::Odd)
    }

    /// Equivalent formula using the Schur complement of the even diagonal block A.
    pub fn berezinian_via_even_block(&self) -> Result<Grassmann, SuperalgebraError> {
        self.schur_berezinian(Parity::Even)
    }

    pub fn verify_berezinian_multiplicativity(
        &self,
        other: &Self,
    ) -> Result<bool, SuperalgebraError> {
        let product = self.multiply(other)?;
        Ok(product.berezinian()? == self.berezinian()?.mul(&other.berezinian()?)?)
    }

    fn schur_berezinian(&self, pivot: Parity) -> Result<Grassmann, SuperalgebraError> {
        if self.parity() != Some(Parity::Even) {
            return Err(SuperalgebraError::Invalid(
                "Berezinian requires an even supermatrix",
            ));
        }
        let complement = pivot.combine(Parity::Odd);
        let diagonal = self.block(pivot, pivot);
        let mut other = self.block(complement, complement);
        let inverse = invert(diagonal.clone())?;
        let left = self.block(complement, pivot);
        let right = self.block(pivot, complement);
        let correction = matrix_product(
            &matrix_product(&left, &inverse, diagonal.len())?,
            &right,
            other.len(),
        )?;
        for (row, terms) in other.iter_mut().zip(correction) {
            for (entry, term) in row.iter_mut().zip(terms) {
                *entry = entry.add(&term.neg())?;
            }
        }
        let pivot_det = determinant(&diagonal)?;
        let schur_det = determinant(&other)?;
        if pivot == Parity::Even {
            pivot_det.mul(&schur_det.inverse()?)
        } else {
            schur_det.mul(&pivot_det.inverse()?)
        }
    }
}

fn matrix_product(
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

fn invert(mut matrix: Vec<Vec<Grassmann>>) -> Result<Vec<Vec<Grassmann>>, SuperalgebraError> {
    let n = matrix.len();
    for (i, row) in matrix.iter_mut().enumerate() {
        row.extend((0..n).map(|j| {
            if i == j {
                Grassmann::one()
            } else {
                Grassmann::default()
            }
        }));
    }
    for k in 0..n {
        let i =
            (k..n)
                .find(|&i| !matrix[i][k].body().is_zero())
                .ok_or(SuperalgebraError::Invalid(
                    "Berezinian pivot block has singular body",
                ))?;
        matrix.swap(i, k);
        let pivot = matrix[k][k].inverse()?;
        for x in &mut matrix[k][k..] {
            *x = pivot.mul(x)?;
        }
        for i in (0..n).filter(|&i| i != k) {
            let scale = matrix[i][k].neg();
            for j in k..2 * n {
                matrix[i][j] = matrix[i][j].add(&scale.mul(&matrix[k][j])?)?;
            }
        }
    }
    Ok(matrix
        .into_iter()
        .map(|row| row.into_iter().skip(n).collect())
        .collect())
}

// Eliminate unit pivots first. The residual purely nilpotent block needs a
// division-free expansion: a singular body need not have zero determinant.
fn determinant(matrix: &[Vec<Grassmann>]) -> Result<Grassmann, SuperalgebraError> {
    let n = matrix.len();
    if n == 0 {
        return Ok(Grassmann::one());
    }
    if let Some(i) = (0..n).find(|&i| !matrix[i][0].body().is_zero()) {
        let row = &matrix[i];
        let pivot = row[0].inverse()?;
        let rest = matrix
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != i)
            .map(|(_, other)| {
                let scale = pivot.mul(&other[0])?.neg();
                other[1..]
                    .iter()
                    .zip(&row[1..])
                    .map(|(x, y)| x.add(&scale.mul(y)?))
                    .collect()
            })
            .collect::<Result<Vec<_>, _>>()?;
        let factor = if i.is_multiple_of(2) {
            row[0].clone()
        } else {
            row[0].neg()
        };
        return factor.mul(&determinant(&rest)?);
    }
    matrix
        .iter()
        .enumerate()
        .filter(|(_, r)| !r[0].is_zero())
        .try_fold(Grassmann::default(), |acc, (i, row)| {
            let rest: Vec<_> = matrix
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != i)
                .map(|(_, r)| r[1..].to_vec())
                .collect();
            let factor = if i.is_multiple_of(2) {
                row[0].clone()
            } else {
                row[0].neg()
            };
            acc.add(&factor.mul(&determinant(&rest)?)?)
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use symrs_core::Expr;

    #[test]
    fn nontrivial_grassmann_berezinians_multiply_and_schur_formulas_agree() {
        let a = Grassmann::generator(0).unwrap();
        let b = Grassmann::generator(1).unwrap();
        let c = Grassmann::generator(2).unwrap();
        let d = Grassmann::generator(3).unwrap();
        let x = Grassmann::from_expr(&Expr::symbol("x")).unwrap();
        let m =
            SuperMatrix::from_rows(1, vec![vec![x.clone(), a], vec![b, Grassmann::one()]]).unwrap();
        let n = SuperMatrix::from_rows(1, vec![vec![Grassmann::one(), c], vec![d, x]]).unwrap();
        assert!(m.verify_berezinian_multiplicativity(&n).unwrap());
        assert_eq!(
            m.berezinian().unwrap(),
            m.berezinian_via_even_block().unwrap()
        );
        assert_eq!(
            m.multiply(&n).unwrap().supertranspose().unwrap(),
            n.supertranspose()
                .unwrap()
                .multiply(&m.supertranspose().unwrap())
                .unwrap()
        );
    }

    #[test]
    fn odd_anticommutator_has_zero_supertrace() {
        let m = SuperMatrix::from_expr_rows(
            1,
            vec![
                vec![Expr::integer(0), Expr::integer(1)],
                vec![Expr::integer(0), Expr::integer(0)],
            ],
        )
        .unwrap();
        let n = m.supertranspose().unwrap();
        assert_eq!(m.parity(), Some(Parity::Odd));
        assert!(m.verify_bracket_trace(&n).unwrap());
        assert!(m.berezinian().is_err());
    }
}
