use std::convert::Infallible;

use num_bigint::BigInt;
use num_traits::Zero;
use symrs_algebra::linear::normal_forms::{DenseMatrix, NormalFormLimits};
use symrs_algebra::linear::{CanonicalRing, FieldRing, RingContext};
use symrs_core::check_cancelled;

use crate::Result;
use crate::complex::{CellularChains, SimplicialComplex};
use crate::field::ExactField;
use crate::matrix::{checked_entry_count, matrix};
use crate::morse::MorseMatching;

mod basis;
use basis::{IntegralCohomology, field_cohomology};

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
    build_ring(
        complex,
        &MorseMatching::coreduction(complex)?,
        &FieldRing(&field.matrix_context()),
        |chains, degree| field_cohomology(field, chains, degree),
    )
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
    let matching = MorseMatching::coreduction(complex)?;
    let degrees = complex.dimension().map_or(0, |d| d + 1);
    // Each Smith basis transform is square. Check before allocating even the
    // rectangular differentials of the critical complex.
    for degree in 0..degrees {
        let count = matching.critical_cells(degree).len();
        limits.check_shape(count, count)?;
    }
    build_ring(complex, &matching, &CanonicalRing, |chains, degree| {
        IntegralCohomology::new(chains, degree, limits)
    })
}

fn build_ring<S: Clone, B: CupBasis<S>>(
    complex: &SimplicialComplex,
    matching: &MorseMatching,
    ring: &impl RingContext<S, Error = Infallible>,
    basis: impl Fn(&CellularChains, usize) -> Result<B>,
) -> Result<CohomologyRing<S>> {
    let chains = matching.morse_complex()?;
    let degrees = chains.cell_counts().len();
    let bases = (0..degrees)
        .map(|degree| basis(&chains, degree))
        .collect::<Result<Vec<_>>>()?;

    // The Morse complex is not simplicial. Multiply on the original simplices
    // and restrict the resulting cocycle before computing quotient coordinates.
    let representatives = bases
        .iter()
        .enumerate()
        .map(|(degree, basis)| matching.lift_cochains(degree, basis.representatives(), ring))
        .collect::<Result<Vec<_>>>()?;
    let multiplication = (0..degrees)
        .map(|p| {
            (0..degrees - p)
                .map(|q| product_table(complex, matching, ring, &representatives, &bases, (p, q)))
                .collect::<Result<Vec<_>>>()
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(CohomologyRing {
        representatives,
        torsion: bases.into_iter().map(CupBasis::into_torsion).collect(),
        multiplication,
    })
}

fn product_table<S: Clone>(
    complex: &SimplicialComplex,
    matching: &MorseMatching,
    ring: &impl RingContext<S, Error = Infallible>,
    representatives: &[DenseMatrix<S>],
    bases: &[impl CupBasis<S>],
    (p, q): (usize, usize),
) -> Result<DenseMatrix<S>> {
    let left = &representatives[p];
    let right = &representatives[q];
    let target = &bases[p + q];
    let rows = left
        .cols()
        .checked_mul(right.cols())
        .ok_or(crate::TopologyError::SizeOverflow)?;
    let columns = target.representatives().cols();
    let mut entries = Vec::with_capacity(checked_entry_count::<S>(rows, columns)?);
    if rows != 0 && columns != 0 {
        let face_pairs = alexander_whitney_faces(complex, p, q)?;
        for i in 0..left.cols() {
            for j in 0..right.cols() {
                check_cancelled()?;
                let cochain = face_pairs.iter().map(|&(front, back)| {
                    let Ok(value) = ring.mul(&left[(front, i)], &right[(back, j)]);
                    value
                });
                let restricted = matching.restrict_cochain(p + q, cochain, ring)?;
                entries.extend(target.coordinates(&restricted)?);
            }
        }
    }
    Ok(DenseMatrix::new(rows, columns, entries)?)
}

fn alexander_whitney_faces(
    complex: &SimplicialComplex,
    p: usize,
    q: usize,
) -> Result<Vec<(usize, usize)>> {
    let front_faces = complex.simplices(p);
    let back_faces = complex.simplices(q);
    complex
        .simplices(p + q)
        .iter()
        .map(|vertices| {
            check_cancelled()?;
            let front = front_faces
                .binary_search_by(|face| face.as_slice().cmp(&vertices[..=p]))
                .expect("the front face belongs to the complex");
            let back = back_faces
                .binary_search_by(|face| face.as_slice().cmp(&vertices[p..]))
                .expect("the back face belongs to the complex");
            Ok((front, back))
        })
        .collect()
}

fn coboundaries(
    chains: &CellularChains,
    degree: usize,
) -> Result<(DenseMatrix<BigInt>, DenseMatrix<BigInt>)> {
    let count = chains.cell_counts()[degree];
    let incoming = match chains.try_boundary(degree)? {
        Some(boundary) => boundary.transpose(),
        None => matrix(count, 0, |_, _| BigInt::zero())?,
    };
    let outgoing = match chains.try_boundary(degree + 1)? {
        Some(boundary) => boundary.transpose(),
        None => matrix(0, count, |_, _| BigInt::zero())?,
    };
    Ok((incoming, outgoing))
}

trait CupBasis<S> {
    fn representatives(&self) -> &DenseMatrix<S>;
    fn coordinates(&self, cocycle: &[S]) -> Result<Vec<S>>;
    fn into_torsion(self) -> Vec<BigInt>;
}
