use num_bigint::BigInt;
use num_traits::Zero;
use symrs_algebra::linear::normal_forms::{DenseMatrix, NormalFormLimits};

use crate::Result;
use crate::complex::{CellularChains, SimplicialComplex};
use crate::field::ExactField;
use crate::matrix::matrix;

mod basis;
use basis::{FieldCohomology, IntegralCohomology};

/// An exact Alexander–Whitney multiplication table in cocycle bases.
///
/// Over the integers the bases present direct sums of cyclic generators, torsion
/// first in divisibility order. Products have canonical residues in torsion slots.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CohomologyRing<S> {
    representatives: Vec<DenseMatrix<S>>,
    torsion: Vec<Vec<BigInt>>,
    multiplication: Vec<Vec<DenseMatrix<S>>>,
}

impl<S> CohomologyRing<S> {
    /// Cocycle representatives as columns; rows follow the simplex order in the given degree.
    #[must_use]
    pub fn representatives(&self, degree: usize) -> Option<&DenseMatrix<S>> {
        self.representatives.get(degree)
    }

    /// Orders of the initial torsion generators. Empty in degrees without torsion.
    #[must_use]
    pub fn torsion(&self, degree: usize) -> &[BigInt] {
        self.torsion.get(degree).map_or(&[], Vec::as_slice)
    }

    /// Returns the product coordinates of generator `i` of degree `p` and generator
    /// `j` of degree `q`. An empty result represents the zero group in degree `p + q`.
    #[must_use]
    pub fn product(&self, p: usize, i: usize, q: usize, j: usize) -> Option<&[S]> {
        let left_count = self.representatives.get(p)?.cols();
        let right_count = self.representatives.get(q)?.cols();
        if i >= left_count || j >= right_count {
            return None;
        }
        let Some(table) = self.structure_constants(p, q) else {
            return Some(&[]);
        };
        let start = (i * right_count + j) * table.cols();
        Some(&table.as_slice()[start..start + table.cols()])
    }

    /// Rows enumerate `(i,j)` in left-major order. Columns index degree `p+q` generators.
    /// Returns `None` outside the dimension of the complex.
    #[must_use]
    pub fn structure_constants(&self, p: usize, q: usize) -> Option<&DenseMatrix<S>> {
        self.multiplication.get(p)?.get(q)
    }
}

/// Computes the simplicial cohomology ring over an exact field, including `Q` and `F_p`.
pub fn field_cohomology_ring<F: ExactField>(
    complex: &SimplicialComplex,
    field: F,
) -> Result<CohomologyRing<F::Scalar>> {
    let chains = complex.cellular_chains()?;
    let bases = (0..chains.cell_counts().len())
        .map(|degree| FieldCohomology::new(field, &chains, degree))
        .collect::<Result<Vec<_>>>()?;
    build_ring(complex, bases, |left, right| field.mul(left, right))
}

/// Computes the integral simplicial cohomology ring, including torsion products.
pub fn integer_cohomology_ring(complex: &SimplicialComplex) -> Result<CohomologyRing<BigInt>> {
    integer_cohomology_ring_with_limits(complex, NormalFormLimits::default())
}

/// Computes the integral ring with explicit exact normal-form reduction limits.
pub fn integer_cohomology_ring_with_limits(
    complex: &SimplicialComplex,
    limits: NormalFormLimits,
) -> Result<CohomologyRing<BigInt>> {
    let chains = complex.cellular_chains()?;
    let bases = (0..chains.cell_counts().len())
        .map(|degree| IntegralCohomology::new(&chains, degree, limits))
        .collect::<Result<Vec<_>>>()?;
    build_ring(complex, bases, |left, right| left * right)
}

fn build_ring<S, B: CupBasis<S>>(
    complex: &SimplicialComplex,
    bases: Vec<B>,
    multiply: impl Fn(&S, &S) -> S,
) -> Result<CohomologyRing<S>> {
    let multiplication = (0..bases.len())
        .map(|p| {
            (0..bases.len() - p)
                .map(|q| product_table(complex, p, q, &bases, &multiply))
                .collect::<Result<Vec<_>>>()
        })
        .collect::<Result<Vec<_>>>()?;
    let (representatives, torsion) = bases.into_iter().map(CupBasis::into_parts).unzip();
    Ok(CohomologyRing {
        representatives,
        torsion,
        multiplication,
    })
}

fn product_table<S, B: CupBasis<S>>(
    complex: &SimplicialComplex,
    p: usize,
    q: usize,
    bases: &[B],
    multiply: impl Fn(&S, &S) -> S,
) -> Result<DenseMatrix<S>> {
    let left = bases[p].representatives();
    let right = bases[q].representatives();
    let target = &bases[p + q];
    let rows = left
        .cols()
        .checked_mul(right.cols())
        .ok_or(crate::TopologyError::SizeOverflow)?;
    let columns = target.representatives().cols();
    let mut entries = Vec::new();
    if rows != 0 && columns != 0 {
        let face_pairs = alexander_whitney_faces(complex, p, q);
        for i in 0..left.cols() {
            for j in 0..right.cols() {
                let cochain: Vec<_> = face_pairs
                    .iter()
                    .map(|&(front, back)| multiply(&left[(front, i)], &right[(back, j)]))
                    .collect();
                entries.extend(target.coordinates(&cochain));
            }
        }
    }
    Ok(DenseMatrix::new(rows, columns, entries)?)
}

fn alexander_whitney_faces(complex: &SimplicialComplex, p: usize, q: usize) -> Vec<(usize, usize)> {
    let front_faces = complex.simplices(p);
    let back_faces = complex.simplices(q);
    complex
        .simplices(p + q)
        .iter()
        .map(|vertices| {
            let front = front_faces
                .binary_search_by(|face| face.as_slice().cmp(&vertices[..=p]))
                .expect("the front face belongs to the complex");
            let back = back_faces
                .binary_search_by(|face| face.as_slice().cmp(&vertices[p..]))
                .expect("the back face belongs to the complex");
            (front, back)
        })
        .collect()
}

fn coboundaries(
    chains: &CellularChains,
    degree: usize,
) -> Result<(DenseMatrix<BigInt>, DenseMatrix<BigInt>)> {
    let count = chains.cell_counts()[degree];
    let incoming = match chains.boundary(degree) {
        Some(boundary) => boundary.transpose(),
        None => matrix(count, 0, |_, _| BigInt::zero())?,
    };
    let outgoing = match chains.boundary(degree + 1) {
        Some(boundary) => boundary.transpose(),
        None => matrix(0, count, |_, _| BigInt::zero())?,
    };
    Ok((incoming, outgoing))
}

trait CupBasis<S> {
    fn representatives(&self) -> &DenseMatrix<S>;
    fn coordinates(&self, cocycle: &[S]) -> Vec<S>;
    fn into_parts(self) -> (DenseMatrix<S>, Vec<BigInt>);
}
