//! Multi-parameter exact Pfaffian systems and their f64 path transport.

use symrs_algebra::{RationalFunction, Symbol};

use crate::ibp::{
    CacheReductionOptions, CacheStats, IbpReductionCache, IntegralFamily, IntegralId, SeedBounds,
};

use crate::flow::cache::BoundarySeed;
use crate::flow::de_system::{
    FamilyReduction, derivative_rational, family_matrices, validate_flow_matrix,
    validate_parameters,
};
use crate::flow::series::{Complex64, LaurentSeries};
use crate::flow::transport::{EvaluationOptions, IntegralEvaluator, TransportedValues};
use crate::flow::{DifferentialEquationSystem, FlowError};

use super::gaussian::{ComplexRational, evaluate_rational};
use super::parallel_map;
use super::path::{ParameterPath, PathSegment};

/// An exact multi-parameter Pfaffian system `dI = sum_k A_k I dlambda_k`.
///
/// Real and imaginary parts of every `A_k` are stored separately as rational
/// functions of the flow parameters and the regulator.  A zero imaginary part
/// is normalized to `None`.  The convention is column-vector (`dI = A I`),
/// matching [`DifferentialEquationSystem`].
#[derive(Clone, Debug)]
pub struct MultiParameterDifferentialEquation {
    parameters: Vec<Symbol>,
    epsilon: Symbol,
    matrices: Vec<Vec<Vec<RationalFunction>>>,
    imaginary: Option<Vec<Vec<Vec<RationalFunction>>>>,
    basis: Option<Vec<IntegralId>>,
    cache_stats: Option<CacheStats>,
}

impl MultiParameterDifferentialEquation {
    /// Wraps one real coefficient matrix per flow parameter.
    ///
    /// `matrices[k]` multiplies `dlambda_k`.  Every matrix must be square,
    /// equally shaped, and carry only the supplied parameters and `epsilon`.
    pub fn from_matrices(
        parameters: Vec<Symbol>,
        epsilon: Symbol,
        matrices: Vec<Vec<Vec<RationalFunction>>>,
    ) -> Result<Self, FlowError> {
        validate_parameters(&parameters, &epsilon)?;
        validate_matrices(&matrices, &parameters, &epsilon)?;
        Ok(Self {
            parameters,
            epsilon,
            matrices,
            imaginary: None,
            basis: None,
            cache_stats: None,
        })
    }

    /// Wraps complex coefficient matrices as exact real and imaginary parts.
    ///
    /// `real[k]` and `imaginary[k]` are the parts of `A_k`.  A zero imaginary
    /// system is normalized to `None`.
    pub fn from_complex_matrices(
        parameters: Vec<Symbol>,
        epsilon: Symbol,
        real: Vec<Vec<Vec<RationalFunction>>>,
        imaginary: Vec<Vec<Vec<RationalFunction>>>,
    ) -> Result<Self, FlowError> {
        validate_parameters(&parameters, &epsilon)?;
        let order = validate_matrices(&real, &parameters, &epsilon)?;
        if imaginary.len() != parameters.len() {
            return Err(FlowError::InvalidInput(
                "imaginary coefficient matrices must match the parameter count".into(),
            ));
        }
        for matrix in &imaginary {
            if validate_flow_matrix(matrix, &parameters, &epsilon)? != order {
                return Err(FlowError::InvalidInput(
                    "imaginary coefficient matrices must match the real matrix shape".into(),
                ));
            }
        }
        let imaginary = (!imaginary
            .iter()
            .flatten()
            .flatten()
            .all(RationalFunction::is_zero))
        .then_some(imaginary);
        Ok(Self {
            parameters,
            epsilon,
            matrices: real,
            imaginary,
            basis: None,
            cache_stats: None,
        })
    }

    /// Builds one exact flow matrix per parameter from an integral family.
    ///
    /// All parameters share one IBP reduction and one basis transformation;
    /// only the differentiated rows differ.  `basis` and `bounds` have the
    /// same meaning as in [`DifferentialEquationSystem::from_family`].
    pub fn from_family(
        family: &IntegralFamily,
        basis: &[IntegralId],
        parameters: Vec<Symbol>,
        epsilon: Symbol,
        bounds: SeedBounds,
    ) -> Result<Self, FlowError> {
        Self::from_family_using(
            family,
            basis,
            parameters,
            epsilon,
            FamilyReduction::Direct(bounds),
        )
    }

    /// Builds one exact flow matrix per parameter using a shared IBP cache.
    ///
    /// One cache request covers the basis and the union of differentiated
    /// integrals in all directions. See [`Self::cache_stats`] for the work used
    /// in this construction and [`DifferentialEquationSystem::from_family_cached`]
    /// for the specialization contract.
    pub fn from_family_cached(
        family: &IntegralFamily,
        basis: &[IntegralId],
        parameters: Vec<Symbol>,
        epsilon: Symbol,
        cache: &IbpReductionCache,
        options: &CacheReductionOptions,
    ) -> Result<Self, FlowError> {
        Self::from_family_using(
            family,
            basis,
            parameters,
            epsilon,
            FamilyReduction::Cached(cache, options),
        )
    }

    /// The flow parameter symbols, in matrix order.
    pub fn parameters(&self) -> &[Symbol] {
        &self.parameters
    }

    /// The regulator symbol, with `d = 4 - 2*epsilon`.
    pub fn epsilon(&self) -> Symbol {
        self.epsilon.clone()
    }

    /// Number of master integrals, equal to the matrix order.
    pub fn dimension(&self) -> usize {
        self.matrices.first().map_or(0, Vec::len)
    }

    /// The integral basis used to build the system, in matrix order.
    pub fn basis(&self) -> Option<&[IntegralId]> {
        self.basis.as_deref()
    }

    /// Real coefficient matrices, one per parameter.
    pub fn matrices(&self) -> &[Vec<Vec<RationalFunction>>] {
        &self.matrices
    }

    /// Work reported by the IBP cache, or `None` for uncached construction.
    pub fn cache_stats(&self) -> Option<CacheStats> {
        self.cache_stats
    }

    /// Exact imaginary coefficient matrices, one per parameter.
    pub fn imaginary_matrices(&self) -> Option<&[Vec<Vec<RationalFunction>>]> {
        self.imaginary.as_deref()
    }

    /// Verifies the exact column-convention flatness condition.
    ///
    /// The residual for every parameter pair `i < j` and matrix entry is
    /// `d_i A_j - d_j A_i + A_j A_i - A_i A_j`, as derived in the module
    /// documentation.  The check is exact rational-function arithmetic, so a
    /// noncommuting flat connection passes only when the derivative terms
    /// cancel the commutator exactly.
    pub fn verify_integrability(&self) -> Result<(), FlowError> {
        let order = self.dimension();
        for first in 0..self.parameters.len() {
            for second in (first + 1)..self.parameters.len() {
                for row in 0..order {
                    for column in 0..order {
                        let mut residual =
                            derivative_entry(self, second, row, column, &self.parameters[first])?
                                .sub(&derivative_entry(
                                self,
                                first,
                                row,
                                column,
                                &self.parameters[second],
                            )?)?;
                        for middle in 0..order {
                            let right = self
                                .entry(second, row, middle)
                                .mul(&self.entry(first, middle, column))?;
                            let left = self
                                .entry(first, row, middle)
                                .mul(&self.entry(second, middle, column))?;
                            residual = residual.add(&right.sub(&left)?)?;
                        }
                        if !residual.is_zero() {
                            return Err(FlowError::NonIntegrable {
                                first: self.parameters[first].clone(),
                                second: self.parameters[second].clone(),
                                row,
                                column,
                            });
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Pulls the system back along one exact complex-rational segment.
    ///
    /// The returned one-parameter system is written in the segment coordinate
    /// `t` in `[0, 1]`, with
    /// `A(t) = sum_k A_k(gamma(t)) gamma_k'(t)`.  A purely real path is
    /// reported as a real [`DifferentialEquationSystem`] with no imaginary
    /// matrix.
    pub fn pullback_along_segment(
        &self,
        segment: &PathSegment,
    ) -> Result<DifferentialEquationSystem, FlowError> {
        if segment.dimension() != self.parameters.len() {
            return Err(FlowError::InvalidInput(format!(
                "path dimension {} does not match {} flow parameters",
                segment.dimension(),
                self.parameters.len()
            )));
        }
        let source = super::path_parameter();
        let parameter = if self.epsilon == source {
            Symbol::new("__flow_path_t")
        } else {
            source
        };
        let maps = segment.coordinates_and_derivatives(&parameter)?;
        let coordinates = maps
            .iter()
            .map(|(coordinate, _)| coordinate.clone())
            .collect::<Vec<_>>();

        let order = self.dimension();
        let mut real = vec![vec![RationalFunction::zero(); order]; order];
        let mut imaginary = vec![vec![RationalFunction::zero(); order]; order];
        for (row, real_row) in real.iter_mut().enumerate() {
            for (column, real_value) in real_row.iter_mut().enumerate() {
                let mut total = ComplexRational::zero();
                for (index, (_, derivative)) in maps.iter().enumerate() {
                    let value = evaluate_rational(
                        &self.entry(index, row, column),
                        &self.parameters,
                        &coordinates,
                        &self.epsilon,
                    )?;
                    total = total.add(&value.mul(derivative)?)?;
                }
                let (real_part, imaginary_part) = total.into_parts();
                *real_value = real_part;
                imaginary[row][column] = imaginary_part;
            }
        }
        DifferentialEquationSystem::from_complex_matrices(
            parameter,
            self.epsilon.clone(),
            real,
            imaginary,
        )
    }

    /// Transports one boundary vector along `path` with f64 arithmetic.
    ///
    /// Every segment is pulled back exactly, then continued by the local-series
    /// [`IntegralEvaluator`] from local `t = 0` to `t = 1`; the output of one
    /// segment seeds the next.  The segment's prescription overrides
    /// `options.thresholds`.  Returned errors are the final segment's per-master
    /// estimates, propagated from the earlier segments.
    pub fn evaluate_path(
        &self,
        boundary: &[LaurentSeries],
        path: &ParameterPath,
        options: EvaluationOptions,
    ) -> Result<(TransportedValues, Vec<f64>), FlowError> {
        self.evaluate_path_inner(boundary, path, options)
    }

    /// Evaluates independent paths from one boundary in input order.
    ///
    /// Uses Rayon when `options.threads != 1` and at least two paths are
    /// supplied; `0` selects the global pool and a positive count builds a
    /// dedicated pool.  Output order is deterministic.
    pub fn evaluate_paths(
        &self,
        boundary: &[LaurentSeries],
        paths: &[ParameterPath],
        options: EvaluationOptions,
    ) -> Result<Vec<(TransportedValues, Vec<f64>)>, FlowError> {
        let mut serial = options;
        serial.threads = 1;
        parallel_map(paths, options.threads, |path| {
            self.evaluate_path_inner(boundary, path, serial)
        })
    }

    fn from_family_using(
        family: &IntegralFamily,
        basis: &[IntegralId],
        parameters: Vec<Symbol>,
        epsilon: Symbol,
        reduction: FamilyReduction<'_>,
    ) -> Result<Self, FlowError> {
        let (matrices, cache_stats) =
            family_matrices(family, basis, &parameters, &epsilon, reduction)?;
        Ok(Self {
            parameters,
            epsilon,
            matrices,
            imaginary: None,
            basis: Some(basis.to_vec()),
            cache_stats,
        })
    }

    fn evaluate_path_inner(
        &self,
        boundary: &[LaurentSeries],
        path: &ParameterPath,
        options: EvaluationOptions,
    ) -> Result<(TransportedValues, Vec<f64>), FlowError> {
        if boundary.len() != self.dimension() {
            return Err(FlowError::InvalidInput(
                "boundary dimension does not match the flow dimension".into(),
            ));
        }
        let initial = (boundary.to_vec(), vec![0.0_f64; self.dimension()]);
        let (values, errors) = path.try_fold_segments(initial, |(values, errors), segment| {
            let system = self.pullback_along_segment(segment)?;
            let mut segment_options = options;
            segment_options.thresholds = segment.prescription();
            let evaluator = IntegralEvaluator::new(&system, segment_options)?;
            let inherited = errors.iter().copied().fold(0.0, f64::max);
            let seed = BoundarySeed::new(Complex64::ZERO, values).with_abs_error(inherited);
            let (transported, errors) = evaluator.evaluate(&seed, Complex64::ONE)?;
            Ok((transported, errors))
        })?;
        Ok((values, errors))
    }

    fn entry(&self, parameter: usize, row: usize, column: usize) -> ComplexRational {
        let real = self.matrices[parameter][row][column].clone();
        let imaginary = self
            .imaginary
            .as_ref()
            .map_or_else(RationalFunction::zero, |matrices| {
                matrices[parameter][row][column].clone()
            });
        ComplexRational::new(real, imaginary)
    }
}

fn validate_matrices(
    matrices: &[Vec<Vec<RationalFunction>>],
    parameters: &[Symbol],
    epsilon: &Symbol,
) -> Result<usize, FlowError> {
    if matrices.len() != parameters.len() {
        return Err(FlowError::InvalidInput(
            "one coefficient matrix is required per flow parameter".into(),
        ));
    }
    let mut order = None;
    for matrix in matrices {
        let current = validate_flow_matrix(matrix, parameters, epsilon)?;
        match order {
            Some(order) if order != current => {
                return Err(FlowError::InvalidInput(
                    "all coefficient matrices must have the same shape".into(),
                ));
            }
            Some(_) => {}
            None => order = Some(current),
        }
    }
    order.ok_or_else(|| {
        FlowError::InvalidInput("a multi-parameter flow requires at least one parameter".into())
    })
}

fn derivative_entry(
    system: &MultiParameterDifferentialEquation,
    parameter_index: usize,
    row: usize,
    column: usize,
    parameter: &Symbol,
) -> Result<ComplexRational, FlowError> {
    let entry = system.entry(parameter_index, row, column);
    Ok(ComplexRational::new(
        derivative_rational(entry.real(), parameter)?,
        derivative_rational(entry.imaginary(), parameter)?,
    ))
}
