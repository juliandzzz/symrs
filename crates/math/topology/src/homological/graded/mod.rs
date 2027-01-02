//! Finitely presented graded Q[x]-modules and homogeneous Schreyer resolutions.

use symrs_algebra::ideal::commutative::SchreyerResolution;
use symrs_algebra::linear::normal_forms::DenseMatrix;
use symrs_algebra::rational::univariate::{PolynomialConversionError, UniPolynomial};

use crate::field::RationalField;
use crate::matrix::{matrix, reduction::rank};
use crate::{Result, TopologyError};

use super::PolynomialRing;
use super::chain::ChainComplex;
use super::module::Module;

/// The cokernel of a homogeneous presentation, optionally with its higher syzygies.
/// A shift is the degree of the corresponding free basis element; x has degree one.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GradedPolynomialModule {
    shifts: Vec<Vec<i128>>,
    presentation: ChainComplex<PolynomialRing>,
}

impl GradedPolynomialModule {
    pub fn new(
        generator_shifts: Vec<i128>,
        relation_shifts: Vec<i128>,
        relations: DenseMatrix<UniPolynomial>,
    ) -> Result<Self> {
        Self::from_graded_chain(vec![generator_shifts, relation_shifts], vec![relations])
    }

    /// Imports a homogeneous resolution of Q[x]/I (or extends a constant ideal to Q[x]).
    /// Rejects multivariate input and bounds the degree before dense scalar conversion.
    pub fn from_schreyer(resolution: &SchreyerResolution, max_entry_degree: usize) -> Result<Self> {
        let variables = resolution.variables();
        if variables.len() > 1 {
            return Err(TopologyError::InvalidGrading);
        }
        let shifts = resolution
            .shifts()
            .ok_or(TopologyError::InvalidGrading)?
            .iter()
            .map(|degree| degree.iter().copied().map(i128::from).collect())
            .collect();
        let differentials = resolution
            .differentials()
            .iter()
            .map(|differential| {
                let rows = differential.row_count();
                let cols = differential.column_count();
                let size = rows.checked_mul(cols).ok_or(TopologyError::SizeOverflow)?;
                let mut entries = Vec::new();
                entries
                    .try_reserve_exact(size)
                    .map_err(|_| TopologyError::SizeOverflow)?;
                for r in 0..rows {
                    for c in 0..cols {
                        let entry = &differential.columns()[c][r];
                        let value = match variables {
                            [variable] => {
                                UniPolynomial::from_polynomial(entry, variable, max_entry_degree)
                                    .map_err(|error| match error {
                                        PolynomialConversionError::VariableMismatch(_) => {
                                            TopologyError::InvalidGrading
                                        }
                                        PolynomialConversionError::DegreeLimit { .. } => {
                                            TopologyError::SizeOverflow
                                        }
                                    })?
                            }
                            _ => UniPolynomial::constant(entry.terms().map(|(_, c)| c).sum()),
                        };
                        entries.push(value);
                    }
                }
                Ok(DenseMatrix::new(rows, cols, entries)?)
            })
            .collect::<Result<Vec<_>>>()?;
        Self::from_graded_chain(shifts, differentials)
    }

    pub fn shifts(&self) -> &[Vec<i128>] {
        &self.shifts
    }

    /// Its presentation sits in degrees one to zero, with syzygies above if imported.
    pub fn presentation(&self) -> &ChainComplex<PolynomialRing> {
        &self.presentation
    }

    pub fn classify(&self) -> Result<Module<PolynomialRing>> {
        Module::from_presentation(PolynomialRing, &self.presentation.boundary(1)?)
    }

    /// Dimension of the component of a specified internal degree over Q.
    pub fn hilbert_function(&self, grade: i128) -> Result<usize> {
        let active = |degree: usize| {
            self.shifts
                .get(degree)
                .into_iter()
                .flatten()
                .enumerate()
                .filter_map(|(i, &shift)| (shift <= grade).then_some((i, shift)))
                .collect::<Vec<_>>()
        };
        let rows = active(0);
        let cols = active(1);
        let boundary = self.presentation.boundary(1)?;
        let evaluated = matrix(rows.len(), cols.len(), |r, c| {
            let (r, target_shift) = rows[r];
            let (c, source_shift) = cols[c];
            entry_degree(source_shift, target_shift).map_or_else(Default::default, |degree| {
                boundary[(r, c)].coefficient(degree)
            })
        })?;
        Ok(rows.len() - rank(RationalField, &evaluated)?)
    }

    fn from_graded_chain(
        shifts: Vec<Vec<i128>>,
        boundaries: Vec<DenseMatrix<UniPolynomial>>,
    ) -> Result<Self> {
        let dimensions = shifts.iter().map(Vec::len).collect();
        let presentation = ChainComplex::new(PolynomialRing, dimensions, boundaries)?;
        for (i, pair) in shifts.windows(2).enumerate() {
            let boundary = presentation.boundary(i + 1)?;
            for (r, &target_shift) in pair[0].iter().enumerate() {
                for (c, &source_shift) in pair[1].iter().enumerate() {
                    let entry = &boundary[(r, c)];
                    if let Some(degree) = entry.degree()
                        && (entry_degree(source_shift, target_shift) != Some(degree)
                            || entry.coefficients()[..degree]
                                .iter()
                                .any(|a| !num_traits::Zero::is_zero(a)))
                    {
                        return Err(TopologyError::InvalidGrading);
                    }
                }
            }
        }
        Ok(Self {
            shifts,
            presentation,
        })
    }
}

fn entry_degree(source: i128, target: i128) -> Option<usize> {
    usize::try_from(source.checked_sub(target)?).ok()
}
