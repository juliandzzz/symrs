//! Filtered simplicial complexes, exact field reduction, and persistence diagrams.

mod diagram;
mod geometry;
mod reduction;

use std::collections::HashMap;

use num_rational::BigRational;
use symrs_algebra::modular::Zp64;

use crate::{Result, TopologyError};

pub use diagram::{
    PersistenceDiagram, PersistenceInterval, bottleneck_distance, wasserstein_distance,
};
pub use geometry::{
    cech, cech_from_squared_distances, cech_from_squared_distances_exact, cech_squared_exact,
    vietoris_rips, vietoris_rips_from_distances, vietoris_rips_from_distances_exact,
    vietoris_rips_squared_exact,
};

/// Filtration parameters supported by this module: finite `f64` and [`BigRational`].
pub trait FiltrationValue: sealed::Sealed + Clone + PartialOrd {}

impl FiltrationValue for f64 {}
impl FiltrationValue for BigRational {}

/// A nonempty simplex with an assigned birth in a [`FilteredComplex`].
#[derive(Clone, Debug, PartialEq)]
pub struct FilteredSimplex<F> {
    vertices: Vec<usize>,
    birth: F,
}

impl<F> FilteredSimplex<F> {
    /// Vertex labels in increasing order; this order fixes the orientation.
    pub fn vertices(&self) -> &[usize] {
        &self.vertices
    }

    pub fn birth(&self) -> &F {
        &self.birth
    }

    pub fn dimension(&self) -> usize {
        self.vertices.len() - 1
    }
}

/// A face-closed filtration of a finite simplicial complex.
#[derive(Clone, Debug, PartialEq)]
pub struct FilteredComplex<F> {
    simplices: Vec<FilteredSimplex<F>>,
}

/// Boundary-matrix reduction strategy.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PersistenceAlgorithm {
    /// Reduce columns in increasing filtration order.
    Standard,
    /// Reduce by descending dimension and clear columns already paired as births.
    Clearing,
}

impl<F: FiltrationValue> FilteredComplex<F> {
    /// Constructs a filtration from `(vertices, birth)` pairs in any order.
    /// Vertex labels need not be consecutive. The empty face is implicit.
    ///
    /// # Errors
    /// Returns [`TopologyError::InvalidSimplex`] for empty or repeated simplices
    /// or repeated vertices, and [`TopologyError::InvalidFiltration`] for an
    /// invalid birth, missing face or face born after its coface.
    pub fn new(simplices: impl IntoIterator<Item = (Vec<usize>, F)>) -> Result<Self> {
        let mut simplices = simplices
            .into_iter()
            .map(|(mut vertices, birth)| {
                vertices.sort_unstable();
                if vertices.is_empty() || vertices.windows(2).any(|w| w[0] == w[1]) {
                    return Err(TopologyError::InvalidSimplex { vertices });
                }
                let Some(birth) = birth.canonical() else {
                    return Err(TopologyError::InvalidFiltration { simplex: vertices });
                };
                Ok(FilteredSimplex { vertices, birth })
            })
            .collect::<Result<Vec<_>>>()?;
        order_simplices(&mut simplices);
        validate_faces(&simplices)?;
        Ok(Self { simplices })
    }

    /// Simplices ordered by birth, then dimension, then vertex labels.
    pub fn simplices(&self) -> &[FilteredSimplex<F>] {
        &self.simplices
    }

    /// Computes ordinary, unreduced persistent homology with coefficients in `F_prime`.
    /// Zero-length bars are omitted. Classes surviving the last filtration value are essential.
    ///
    /// # Errors
    /// Returns [`TopologyError::InvalidPrime`] if `prime` is not prime.
    pub fn persistent_homology(
        &self,
        prime: u64,
        algorithm: PersistenceAlgorithm,
    ) -> Result<PersistenceDiagram<F>> {
        let field = Zp64::new(prime).ok_or(TopologyError::InvalidPrime(prime))?;
        Ok(reduction::reduce(&self.simplices, field, algorithm))
    }
}

fn order_simplices<F: FiltrationValue>(simplices: &mut [FilteredSimplex<F>]) {
    simplices.sort_unstable_by(|a, b| {
        compare(&a.birth, &b.birth)
            .then_with(|| a.dimension().cmp(&b.dimension()))
            .then_with(|| a.vertices.cmp(&b.vertices))
    });
}

fn validate_faces<F: FiltrationValue>(simplices: &[FilteredSimplex<F>]) -> Result<()> {
    let mut present = HashMap::with_capacity(simplices.len());
    for simplex in simplices {
        if present.insert(simplex.vertices(), &simplex.birth).is_some() {
            return Err(TopologyError::InvalidSimplex {
                vertices: simplex.vertices.clone(),
            });
        }
    }
    for simplex in simplices {
        for face in boundary_faces(simplex.vertices()) {
            if present
                .get(face.as_slice())
                .is_none_or(|&birth| birth > &simplex.birth)
            {
                return Err(TopologyError::InvalidFiltration {
                    simplex: simplex.vertices.clone(),
                });
            }
        }
    }
    Ok(())
}

fn boundary_faces(vertices: &[usize]) -> impl Iterator<Item = Vec<usize>> + '_ {
    let boundary_size = if vertices.len() == 1 {
        0
    } else {
        vertices.len()
    };
    (0..boundary_size).map(|i| [&vertices[..i], &vertices[i + 1..]].concat())
}

fn compare<F: FiltrationValue>(left: &F, right: &F) -> std::cmp::Ordering {
    left.partial_cmp(right)
        .expect("filtration values are validated")
}

mod sealed {
    use num_rational::BigRational;
    use num_traits::Zero;

    pub trait Sealed: Sized {
        fn canonical(self) -> Option<Self>;
    }

    impl Sealed for f64 {
        fn canonical(self) -> Option<Self> {
            self.is_finite().then_some(self)
        }
    }

    impl Sealed for BigRational {
        fn canonical(self) -> Option<Self> {
            (!self.denom().is_zero()).then(|| self.reduced())
        }
    }
}

#[cfg(test)]
mod tests;
