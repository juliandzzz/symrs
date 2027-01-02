use std::cmp::Ordering;
use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero;
use thiserror::Error;

use crate::math::solving::polyhedra::{
    HPolyhedron, Halfspace, PolyhedronError, PolyhedronLimits, VPolyhedron,
};

use super::scalar::{Tropical, orient, prefers};

/// Bounds the input whose monomial dominance regions define the hypersurface.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TropicalPolynomialLimits {
    max_dimension: usize,
    max_terms: usize,
}

impl Default for TropicalPolynomialLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl TropicalPolynomialLimits {
    /// Removes work limits; representation and allocation checks still apply.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_dimension: usize::MAX,
            max_terms: usize::MAX,
        }
    }

    #[must_use]
    pub const fn with_max_dimension(mut self, max_dimension: usize) -> Self {
        self.max_dimension = max_dimension;
        self
    }

    #[must_use]
    pub const fn with_max_terms(mut self, max_terms: usize) -> Self {
        self.max_terms = max_terms;
        self
    }
}

#[derive(Debug, Error)]
pub enum TropicalPolynomialError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("tropical polynomial limits must be positive")]
    ZeroLimit,
    #[error("tropical polynomial dimension {dimension} exceeds limit {limit}")]
    DimensionLimit { dimension: usize, limit: usize },
    #[error("tropical polynomial term count {terms} exceeds limit {limit}")]
    TermLimit { terms: usize, limit: usize },
    #[error("term {term} has {actual} exponents, expected {expected}")]
    ExponentDimension {
        term: usize,
        actual: usize,
        expected: usize,
    },
    #[error("evaluation point has {actual} coordinates, expected {expected}")]
    PointDimension { actual: usize, expected: usize },
    #[error(transparent)]
    Polyhedron(#[from] PolyhedronError),
}

/// One affine form in a tropical Laurent polynomial.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TropicalTerm {
    pub exponents: Vec<BigInt>,
    pub coefficient: BigRational,
}

/// A concave min-plus or convex max-plus envelope of affine forms.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TropicalPolynomial<const MAX: bool> {
    dimension: usize,
    terms: Vec<TropicalTerm>,
}

/// A closed piece of the bend locus where the two indicated monomials are optimal.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TropicalBendCell {
    /// Indices in the polynomial’s canonical term order.
    pub term_pair: [usize; 2],
    /// Generating points, or vertices modulo lineality.
    pub points: Vec<Vec<BigRational>>,
    pub rays: Vec<Vec<BigRational>>,
    pub lineality: Vec<Vec<BigRational>>,
}

impl<const MAX: bool> TropicalPolynomial<MAX> {
    /// Combines repeated exponents by retaining the coefficient preferred by the semiring.
    pub fn new(
        dimension: usize,
        terms: Vec<TropicalTerm>,
        limits: TropicalPolynomialLimits,
    ) -> Result<Self, TropicalPolynomialError> {
        symrs_core::check_cancelled()?;
        if limits.max_dimension == 0 || limits.max_terms == 0 {
            return Err(TropicalPolynomialError::ZeroLimit);
        }
        if dimension > limits.max_dimension {
            return Err(TropicalPolynomialError::DimensionLimit {
                dimension,
                limit: limits.max_dimension,
            });
        }
        if terms.len() > limits.max_terms {
            return Err(TropicalPolynomialError::TermLimit {
                terms: terms.len(),
                limit: limits.max_terms,
            });
        }
        let mut canonical = BTreeMap::<_, BigRational>::new();
        for (
            term,
            TropicalTerm {
                exponents,
                coefficient,
            },
        ) in terms.into_iter().enumerate()
        {
            symrs_core::check_cancelled()?;
            if exponents.len() != dimension {
                return Err(TropicalPolynomialError::ExponentDimension {
                    term,
                    actual: exponents.len(),
                    expected: dimension,
                });
            }
            match canonical.entry(exponents) {
                Entry::Vacant(slot) => {
                    slot.insert(coefficient);
                }
                Entry::Occupied(mut slot) if prefers::<MAX>(&coefficient, slot.get()) => {
                    slot.insert(coefficient);
                }
                Entry::Occupied(_) => {}
            }
        }
        let terms = canonical
            .into_iter()
            .map(|(exponents, coefficient)| TropicalTerm {
                exponents,
                coefficient,
            })
            .collect();
        Ok(Self { dimension, terms })
    }

    #[must_use]
    pub fn terms(&self) -> &[TropicalTerm] {
        &self.terms
    }

    /// Evaluates the envelope and reports all terms attaining the optimum.
    pub fn evaluate(
        &self,
        point: &[BigRational],
    ) -> Result<(Tropical<MAX>, Vec<usize>), TropicalPolynomialError> {
        symrs_core::check_cancelled()?;
        if point.len() != self.dimension {
            return Err(TropicalPolynomialError::PointDimension {
                actual: point.len(),
                expected: self.dimension,
            });
        }
        self.optimal_terms(point)
    }

    /// Covers the bend locus by closed polyhedra on which a pair of forms tie for the optimum.
    /// The cover can contain overlapping or repeated geometric cells with different labels.
    pub fn bend_locus(
        &self,
        limits: PolyhedronLimits,
    ) -> Result<Vec<TropicalBendCell>, TropicalPolynomialError> {
        symrs_core::check_cancelled()?;
        let mut cells = Vec::new();
        for (i, left) in self
            .terms
            .iter()
            .enumerate()
            .take(self.terms.len().saturating_sub(1))
        {
            let region = self.dominance_region(i, limits)?;
            for (j, right) in self.terms.iter().enumerate().skip(i + 1) {
                symrs_core::check_cancelled()?;
                let delta = exponent_difference(left, right);
                let bound = &right.coefficient - &left.coefficient;
                let on_face = |point: &Vec<BigRational>| dot(&delta, point) == bound;
                let points: Vec<_> = region
                    .points()
                    .iter()
                    .filter(|p| on_face(p))
                    .cloned()
                    .collect();
                if !points.is_empty() {
                    cells.push(TropicalBendCell {
                        term_pair: [i, j],
                        points,
                        rays: region
                            .rays()
                            .iter()
                            .filter(|r| dot(&delta, r).is_zero())
                            .cloned()
                            .collect(),
                        lineality: region.lineality().to_vec(),
                    });
                }
            }
        }
        Ok(cells)
    }

    /// Returns maximal marked Newton cells as sorted sets of canonical term indices.
    /// Each cell is the convex hull of those exponents; max-plus negates the lift heights.
    pub fn regular_newton_subdivision(
        &self,
        limits: PolyhedronLimits,
    ) -> Result<Vec<Vec<usize>>, TropicalPolynomialError> {
        symrs_core::check_cancelled()?;
        let mut faces = BTreeSet::new();
        for i in 0..self.terms.len() {
            symrs_core::check_cancelled()?;
            let region = self.dominance_region(i, limits)?;
            // The tight normals at a vertex fix its coset modulo lineality,
            // so its active set cannot be enlarged elsewhere.
            for point in region.points() {
                faces.insert(self.optimal_terms(point)?.1);
            }
        }
        Ok(faces.into_iter().collect())
    }

    fn dominance_region(
        &self,
        index: usize,
        limits: PolyhedronLimits,
    ) -> Result<VPolyhedron, TropicalPolynomialError> {
        let left = &self.terms[index];
        let inequalities = self
            .terms
            .iter()
            .enumerate()
            .filter(|&(j, _)| j != index)
            .map(|(_, right)| {
                symrs_core::check_cancelled()?;
                Ok(Halfspace::new(
                    exponent_difference(left, right)
                        .into_iter()
                        .map(orient::<MAX>)
                        .collect(),
                    orient::<MAX>(&right.coefficient - &left.coefficient),
                ))
            })
            .collect::<Result<Vec<_>, symrs_core::Cancelled>>()?;
        Ok(HPolyhedron::new(self.dimension, inequalities, limits)?.to_v(limits)?)
    }

    fn optimal_terms(
        &self,
        point: &[BigRational],
    ) -> Result<(Tropical<MAX>, Vec<usize>), TropicalPolynomialError> {
        let mut best = Tropical::Infinity;
        let mut active = Vec::new();
        for (i, term) in self.terms.iter().enumerate() {
            symrs_core::check_cancelled()?;
            let value = term
                .exponents
                .iter()
                .zip(point)
                .fold(term.coefficient.clone(), |sum, (power, x)| sum + x * power);
            let order = best.as_finite().map_or(Ordering::Less, |old| {
                if prefers::<MAX>(&value, old) {
                    Ordering::Less
                } else if &value == old {
                    Ordering::Equal
                } else {
                    Ordering::Greater
                }
            });
            match order {
                Ordering::Less => {
                    best = Tropical::Finite(value);
                    active.clear();
                    active.push(i);
                }
                Ordering::Equal => active.push(i),
                Ordering::Greater => {}
            }
        }
        Ok((best, active))
    }
}

fn exponent_difference(left: &TropicalTerm, right: &TropicalTerm) -> Vec<BigRational> {
    left.exponents
        .iter()
        .zip(&right.exponents)
        .map(|(a, b)| BigRational::from_integer(a - b))
        .collect()
}

fn dot(left: &[BigRational], right: &[BigRational]) -> BigRational {
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}
