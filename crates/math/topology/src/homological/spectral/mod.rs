//! Column spectral sequence of finite first-quadrant double complexes.

use std::collections::BTreeMap;

use symrs_algebra::linear::normal_forms::DenseMatrix;

use crate::field::ExactField;
use crate::matrix::{
    matrix,
    reduction::{FieldBasis, nullspace, product},
};
use crate::{Result, TopologyError};

mod double;
pub use double::{DoubleCell, DoubleComplex};

/// The page E_r, with representatives of each term and actual d_r matrices.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SpectralPage<T> {
    number: usize,
    terms: BTreeMap<(usize, usize), SpectralTerm<T>>,
}

impl<T> SpectralPage<T> {
    pub fn number(&self) -> usize {
        self.number
    }

    /// A missing term is zero. Only bidegrees supported on E_0 are stored.
    pub fn term(&self, p: usize, q: usize) -> Option<&SpectralTerm<T>> {
        self.terms.get(&(p, q))
    }

    pub fn dimension(&self, p: usize, q: usize) -> usize {
        self.term(p, q)
            .map_or(0, |term| term.representatives.cols())
    }
}

/// Columns of `representatives` lift the basis of E_r^(p,q) to the total complex.
/// Columns of `differential` use that basis, and rows use the target term's basis.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SpectralTerm<T> {
    pub representatives: DenseMatrix<T>,
    pub differential: DenseMatrix<T>,
    /// Target of d_r, or None if it lies outside the first quadrant.
    pub target: Option<(usize, usize)>,
}

impl<F: ExactField> DoubleComplex<F> {
    /// Computes E_r and d_r of bidegree (-r, r-1).
    pub fn page(&self, r: usize) -> Result<SpectralPage<F::Scalar>> {
        let mut bases = BTreeMap::new();
        for (p, q) in self.bidegrees() {
            bases.insert((p, q), self.page_basis(r, p, p + q)?);
        }
        let field = self.total_complex().ring();
        let terms = bases
            .iter()
            .map(|(&(p, q), base)| {
                let n = p + q;
                let representatives = base.basis.basis_matrix(base.denominator)?;
                let target = p.checked_sub(r).and_then(|dest_p| {
                    n.checked_sub(1)?
                        .checked_sub(dest_p)
                        .map(|dest_q| (dest_p, dest_q))
                });
                let differential = match target.and_then(|key| bases.get(&key)) {
                    Some(destination) => {
                        let images =
                            product(field, &self.total_complex().boundary(n)?, &representatives)?;
                        destination.quotient_coordinates(&images)?
                    }
                    None => matrix(0, representatives.cols(), |_, _| unreachable!())?,
                };
                Ok((
                    (p, q),
                    SpectralTerm {
                        representatives,
                        differential,
                        target,
                    },
                ))
            })
            .collect::<Result<_>>()?;
        Ok(SpectralPage { number: r, terms })
    }

    /// Returns E_0 through a guaranteed stable page E_infinity.
    /// The last page is the associated graded of total homology, not a choice
    /// of splitting of its filtration.
    pub fn spectral_sequence(&self) -> Result<Vec<SpectralPage<F::Scalar>>> {
        let (first, last) = self
            .bidegrees()
            .map(|(p, _)| p)
            .fold(None, |bounds, p| {
                Some(bounds.map_or((p, p), |(low, high): (usize, usize)| {
                    (low.min(p), high.max(p))
                }))
            })
            .unwrap_or((0, 0));
        let stable = (last - first)
            .checked_add(1)
            .ok_or(TopologyError::SizeOverflow)?;
        (0..=stable).map(|r| self.page(r)).collect()
    }

    fn page_basis(&self, r: usize, p: usize, n: usize) -> Result<PageBasis<F>> {
        let total = self.total_complex();
        let mut basis = FieldBasis::new(total.ring(), total.dimension(n));
        let previous = p.checked_sub(1);
        let target = p.checked_sub(r);
        // E_r = Z_r(p,n) / (Z_(r-1)(p-1,n) + d Z_(r-1)(p+r-1,n+1)).
        // At r=0, only the previous filtration level is quotiented out.
        basis.insert_columns(&self.filtered_cycles(
            n,
            previous,
            if r == 0 { previous } else { target },
        )?);
        if r > 0 {
            let above = n.checked_add(1).ok_or(TopologyError::SizeOverflow)?;
            let incoming = self.filtered_cycles(above, Some(p.saturating_add(r - 1)), Some(p))?;
            let boundaries = product(total.ring(), &total.boundary(above)?, &incoming)?;
            basis.insert_columns(&boundaries);
        }
        let denominator = basis.dimension();
        basis.insert_columns(&self.filtered_cycles(n, Some(p), target)?);
        Ok(PageBasis { basis, denominator })
    }

    fn filtered_cycles(
        &self,
        n: usize,
        source_column: Option<usize>,
        target_column: Option<usize>,
    ) -> Result<DenseMatrix<F::Scalar>> {
        let total = self.total_complex();
        let ambient = total.dimension(n);
        let width = self.prefix(n, source_column);
        let boundary = total.boundary(n)?;
        let target_prefix = n
            .checked_sub(1)
            .map_or(0, |m| self.prefix(m, target_column));
        if target_prefix == boundary.rows() {
            return matrix(ambient, width, |i, j| {
                if i == j {
                    total.ring().one()
                } else {
                    total.ring().zero()
                }
            });
        }
        // Z_r consists of vectors in F_p whose differential has no component above F_(p-r).
        let constraint = matrix(boundary.rows() - target_prefix, width, |i, j| {
            boundary[(target_prefix + i, j)].clone()
        })?;
        let cycles = nullspace(total.ring(), &constraint)?;
        matrix(ambient, cycles.cols(), |i, j| {
            if i < width {
                cycles[(i, j)].clone()
            } else {
                total.ring().zero()
            }
        })
    }
}

struct PageBasis<F: ExactField> {
    basis: FieldBasis<F>,
    denominator: usize,
}

impl<F: ExactField> PageBasis<F> {
    fn quotient_coordinates(
        &self,
        images: &DenseMatrix<F::Scalar>,
    ) -> Result<DenseMatrix<F::Scalar>> {
        let columns = (0..images.cols())
            .map(|col| {
                let image = (0..images.rows())
                    .map(|r| images[(r, col)].clone())
                    .collect::<Vec<_>>();
                self.basis
                    .coordinates(&image)
                    .expect("d_r takes filtered cycles to filtered cycles")
            })
            .collect::<Vec<_>>();
        matrix(
            self.basis.dimension() - self.denominator,
            images.cols(),
            |r, c| columns[c][self.denominator + r].clone(),
        )
    }
}
