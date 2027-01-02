use super::{Grassmann, Parity, SuperalgebraError};
use symrs_algebra::linear::{RingContext, charpoly, normal_forms::DenseMatrix};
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
        let entries = matrix_product(&self.entries, |i, j| &other.entries[i][j], n)?;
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
        // Both diagonal blocks and the Schur complement lie in the commutative
        // even subalgebra, so the adjugate formula needs just one pivot inverse.
        let complement = pivot.combine(Parity::Odd);
        let diagonal = square(self.block(pivot, pivot))?;
        let (pivot_det, adjugate) =
            charpoly::determinant_and_adjugate_with(&EvenGrassmann, &diagonal)?
                .expect("square diagonal block");
        if pivot_det.body().is_zero() {
            return Err(SuperalgebraError::Invalid(
                "Berezinian pivot block has singular body",
            ));
        }
        let reciprocal = pivot_det.inverse()?;
        let mut other = self.block(complement, complement);
        let left = self.block(complement, pivot);
        let right = self.block(pivot, complement);
        let product = matrix_product(&left, |i, j| &adjugate[(i, j)], diagonal.rows())?;
        let correction = matrix_product(&product, |i, j| &right[i][j], other.len())?;
        for (row, terms) in other.iter_mut().zip(correction) {
            for (entry, term) in row.iter_mut().zip(terms) {
                *entry = entry.add(&term.mul(&reciprocal)?.neg())?;
            }
        }
        // A purely nilpotent Schur block need not have zero determinant.
        let schur = square(other)?;
        let mut coefficients = charpoly::characteristic_polynomial_with(&EvenGrassmann, &schur)?
            .expect("square Schur complement");
        let constant = coefficients.pop().expect("monic characteristic polynomial");
        let schur_det = if schur.rows().is_multiple_of(2) {
            constant
        } else {
            constant.neg()
        };
        if pivot == Parity::Even {
            pivot_det.mul(&schur_det.inverse()?)
        } else {
            schur_det.mul(&reciprocal)
        }
    }
}

fn matrix_product<'a>(
    left: &[Vec<Grassmann>],
    right: impl Fn(usize, usize) -> &'a Grassmann,
    columns: usize,
) -> Result<Vec<Vec<Grassmann>>, SuperalgebraError> {
    left.iter()
        .map(|row| {
            crate::check_cancelled()?;
            (0..columns)
                .map(|j| {
                    row.iter()
                        .enumerate()
                        .map(|(k, a)| (a, right(k, j)))
                        .filter(|(a, b)| !a.is_zero() && !b.is_zero())
                        .try_fold(Grassmann::default(), |acc, (a, b)| acc.add(&a.mul(b)?))
                })
                .collect()
        })
        .collect()
}

fn square(rows: Vec<Vec<Grassmann>>) -> Result<DenseMatrix<Grassmann>, SuperalgebraError> {
    Ok(DenseMatrix::new(
        rows.len(),
        rows.len(),
        rows.into_iter().flatten().collect(),
    )?)
}

struct EvenGrassmann;

impl RingContext<Grassmann> for EvenGrassmann {
    type Error = SuperalgebraError;

    fn zero(&self) -> Grassmann {
        Grassmann::default()
    }
    fn one(&self) -> Grassmann {
        Grassmann::one()
    }
    fn try_is_zero(&self, x: &Grassmann) -> Result<bool, Self::Error> {
        Ok(x.is_zero())
    }
    fn add(&self, x: &Grassmann, y: &Grassmann) -> Result<Grassmann, Self::Error> {
        x.add(y)
    }
    fn sub(&self, x: &Grassmann, y: &Grassmann) -> Result<Grassmann, Self::Error> {
        x.add(&y.neg())
    }
    fn mul(&self, x: &Grassmann, y: &Grassmann) -> Result<Grassmann, Self::Error> {
        x.mul(y)
    }
    fn neg(&self, x: &Grassmann) -> Result<Grassmann, Self::Error> {
        Ok(x.neg())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use symrs_core::Expr;

    #[test]
    fn singular_body_can_have_nonzero_berezinian() {
        let pair = |i| {
            Grassmann::generator(i)
                .unwrap()
                .mul(&Grassmann::generator(i + 1).unwrap())
                .unwrap()
        };
        let x = pair(0);
        let y = pair(2);
        let z = Grassmann::default();
        let matrix =
            SuperMatrix::from_rows(2, vec![vec![z.clone(), x.clone()], vec![y.clone(), z]])
                .unwrap();
        assert_eq!(matrix.berezinian().unwrap(), x.mul(&y).unwrap().neg());
        assert!(matches!(
            matrix.berezinian_via_even_block(),
            Err(SuperalgebraError::Invalid(_))
        ));
    }

    #[test]
    fn dense_nilpotent_blocks_scale_beyond_cofactor_expansion() {
        let x = Grassmann::generator(0)
            .unwrap()
            .mul(&Grassmann::generator(1).unwrap())
            .unwrap();
        for n in [12, 20, 32] {
            let matrix = SuperMatrix::from_rows(n, vec![vec![x.clone(); n]; n]).unwrap();
            assert!(matrix.berezinian().unwrap().is_zero());
        }
    }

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
