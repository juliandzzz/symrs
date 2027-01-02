//! Multi-parameter exact Pfaffian systems and their f64 path transport.

use std::collections::{BTreeSet, HashMap};

use symrs::math::diffeq::{PfaffianConnection, PfaffianError};
use symrs_algebra::{
    RationalFunction, RationalFunctionError, RationalFunctionMatrix as Matrix,
    RationalFunctionMatrixError, Symbol,
};

use crate::ibp::batch::BatchPool;
use crate::ibp::{
    CacheReductionOptions, CacheStats, IbpReductionCache, IntegralFamily, IntegralId, SeedBounds,
};

use crate::flow::cache::BoundarySeed;
use crate::flow::de_system::spectator::spectator_symbols;
use crate::flow::de_system::{
    FamilyReduction, family_matrices, substitute_entries, validate_flow_matrix,
    validate_parameters, validate_substitution,
};
use crate::flow::series::{Complex64, LaurentSeries};
use crate::flow::transport::{EvaluationOptions, IntegralEvaluator, TransportedValues};
use crate::flow::{DifferentialEquationSystem, FlowError};

use super::gaussian::{ComplexRational, evaluate_rational};
use super::path::{ParameterPath, PathSegment};

/// An exact multi-parameter Pfaffian system `dI = sum_k A_k I dlambda_k`.
///
/// Real and imaginary parts of every `A_k` are stored separately as rational
/// functions of active parameters, the regulator and spectators. A zero imaginary part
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
    /// equally shaped, with any additional symbols treated as spectators.
    pub fn from_matrices(
        parameters: Vec<Symbol>,
        epsilon: Symbol,
        matrices: Vec<Vec<Vec<RationalFunction>>>,
    ) -> Result<Self, FlowError> {
        validate_parameters(&parameters, &epsilon)?;
        validate_matrices(&matrices, &parameters)?;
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
        let order = validate_matrices(&real, &parameters)?;
        if imaginary.len() != parameters.len() {
            return Err(FlowError::InvalidInput(
                "imaginary coefficient matrices must match the parameter count".into(),
            ));
        }
        for matrix in &imaginary {
            if validate_flow_matrix(matrix)? != order {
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

    /// Real coefficient matrix for a single flow parameter, if present.
    pub fn matrix(&self, parameter: &Symbol) -> Option<&[Vec<RationalFunction>]> {
        let index = self.parameters.iter().position(|item| item == parameter)?;
        Some(&self.matrices[index])
    }

    /// Exact imaginary coefficient matrix for a single flow parameter, if present.
    pub fn imaginary_matrix(&self, parameter: &Symbol) -> Option<&[Vec<RationalFunction>]> {
        let index = self.parameters.iter().position(|item| item == parameter)?;
        self.imaginary
            .as_deref()
            .map(|matrices| matrices[index].as_slice())
    }

    /// Symbols that are neither active Pfaffian directions nor the regulator.
    pub fn spectator_symbols(&self) -> Result<BTreeSet<Symbol>, symrs_core::Cancelled> {
        spectator_symbols(
            self.matrices
                .iter()
                .chain(self.imaginary.iter().flatten())
                .flatten()
                .flatten(),
            &self.parameters,
            &self.epsilon,
        )
    }

    /// Fix all directions except `parameter` as symbolic constants.
    pub fn project(&self, parameter: &Symbol) -> Result<DifferentialEquationSystem, FlowError> {
        symrs_core::check_cancelled()?;
        let real = self
            .matrix(parameter)
            .ok_or_else(|| {
                FlowError::InvalidInput(format!("unknown flow parameter {}", parameter.name()))
            })?
            .to_vec();
        let result = match self.imaginary_matrix(parameter) {
            Some(imaginary) => DifferentialEquationSystem::from_complex_matrices(
                parameter.clone(),
                self.epsilon.clone(),
                real,
                imaginary.to_vec(),
            )?,
            None => DifferentialEquationSystem::from_matrix(
                parameter.clone(),
                self.epsilon.clone(),
                real,
            )?,
        };
        Ok(result.with_basis(self.basis(), self.cache_stats))
    }

    /// Simultaneously substitute inert parameters in every direction.
    pub fn substitute(
        &self,
        replacements: &HashMap<Symbol, RationalFunction>,
    ) -> Result<Self, FlowError> {
        validate_substitution(replacements, &self.parameters, &self.epsilon)?;
        let mut result = self.clone();
        substitute_entries(
            result
                .matrices
                .iter_mut()
                .chain(result.imaginary.iter_mut().flatten())
                .flatten()
                .flatten(),
            replacements,
        )?;
        result.imaginary = result
            .imaginary
            .filter(|m| m.iter().flatten().flatten().any(|e| !e.is_zero()));
        Ok(result)
    }

    /// Verifies the exact column-convention flatness condition.
    ///
    /// The residual for every parameter pair `i < j` and matrix entry is
    /// `d_i A_j - d_j A_i + A_j A_i - A_i A_j`, as derived in the module
    /// documentation.  The check is exact rational-function arithmetic, so a
    /// noncommuting flat connection passes only when the derivative terms
    /// cancel the commutator exactly.
    pub fn verify_integrability(&self) -> Result<(), FlowError> {
        symrs_core::check_cancelled()?;
        let order = self.dimension();
        let connection = self.connection()?;
        for first in 0..self.parameters.len() {
            for second in (first + 1)..self.parameters.len() {
                let curvature = connection
                    .curvature(first, second)
                    .map_err(connection_error)?;
                for (row, entries) in curvature.iter_rows().take(order).enumerate() {
                    for column in 0..order {
                        if !entries[column].is_zero()
                            || entries.get(column + order).is_some_and(|im| !im.is_zero())
                        {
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
        symrs_core::check_cancelled()?;
        if segment.dimension() != self.parameters.len() {
            return Err(FlowError::InvalidInput(format!(
                "path dimension {} does not match {} flow parameters",
                segment.dimension(),
                self.parameters.len()
            )));
        }
        let spectators = self.spectator_symbols()?;
        let mut parameter = super::path_parameter();
        while parameter == self.epsilon || spectators.contains(&parameter) {
            parameter = Symbol::new(format!("__flow_path_{}", parameter.name()));
        }
        let maps = segment.coordinates_and_derivatives(&parameter)?;
        let coordinates = maps
            .iter()
            .map(|(coordinate, _)| coordinate.clone())
            .collect::<Vec<_>>();
        if coordinates.iter().all(|c| c.imaginary().is_zero()) {
            let path = coordinates
                .into_iter()
                .map(|c| c.into_parts().0)
                .collect::<Vec<_>>();
            let matrix = self
                .connection()?
                .pullback(&parameter, &path)
                .map_err(connection_error)?;
            let n = self.dimension();
            let rows = || matrix.iter_rows().take(n);
            let real = rows().map(|row| row[..n].to_vec()).collect();
            let system = if self.imaginary.is_some() {
                let imaginary = rows().map(|row| row[n..].to_vec()).collect();
                DifferentialEquationSystem::from_complex_matrices(
                    parameter,
                    self.epsilon.clone(),
                    real,
                    imaginary,
                )?
            } else {
                DifferentialEquationSystem::from_matrix(parameter, self.epsilon.clone(), real)?
            };
            return Ok(system.with_basis(self.basis(), self.cache_stats));
        }

        let order = self.dimension();
        let mut real = vec![vec![RationalFunction::zero(); order]; order];
        let mut imaginary = vec![vec![RationalFunction::zero(); order]; order];
        for (row, real_row) in real.iter_mut().enumerate() {
            for (column, real_value) in real_row.iter_mut().enumerate() {
                symrs_core::check_cancelled()?;
                let mut total = ComplexRational::zero();
                for (index, (_, derivative)) in maps.iter().enumerate() {
                    let value = evaluate_rational(
                        &self.entry(index, row, column),
                        &self.parameters,
                        &coordinates,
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
        .map(|system| system.with_basis(self.basis(), self.cache_stats))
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
        if boundary.len() != self.dimension() {
            return Err(FlowError::InvalidInput(
                "boundary dimension does not match the flow dimension".into(),
            ));
        }
        let initial = (boundary.to_vec(), vec![0.0_f64; self.dimension()]);
        path.try_fold_segments(initial, |(values, errors), segment| {
            let system = self.pullback_along_segment(segment)?;
            let evaluator = IntegralEvaluator::new(
                &system,
                EvaluationOptions {
                    thresholds: segment.prescription(),
                    threads: 1,
                    ..options
                },
            )?;
            let inherited = errors.iter().copied().fold(0.0, f64::max);
            let seed = BoundarySeed::new(Complex64::ZERO, values).with_abs_error(inherited);
            evaluator.evaluate(&seed, Complex64::ONE)
        })
    }

    /// Evaluates independent paths from one boundary in input order.
    ///
    /// At least two paths can run in parallel. Nested evaluations reuse the
    /// calling Rayon pool.
    pub fn evaluate_paths(
        &self,
        boundary: &[LaurentSeries],
        paths: &[ParameterPath],
        options: EvaluationOptions,
    ) -> Result<Vec<(TransportedValues, Vec<f64>)>, FlowError> {
        crate::flow::evaluate_batch(&BatchPool::new(options.threads), paths, 2, |path| {
            self.evaluate_path(boundary, path, options)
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

    // Realify Gaussian matrices on (Y, iY); the first block row carries the
    // real and imaginary parts of every curvature or real-path pullback.
    fn connection(&self) -> Result<PfaffianConnection, FlowError> {
        let matrices = self
            .matrices
            .iter()
            .enumerate()
            .map(|(i, real)| {
                symrs_core::check_cancelled()?;
                let rows = if let Some(imaginary) = &self.imaginary {
                    let pairs = real.iter().zip(&imaginary[i]);
                    let top = pairs
                        .clone()
                        .map(|(r, im)| r.iter().chain(im).cloned().collect());
                    let bottom = pairs.map(|(r, im)| {
                        im.iter()
                            .map(RationalFunction::neg)
                            .chain(r.iter().cloned())
                            .collect()
                    });
                    top.chain(bottom).collect()
                } else {
                    real.clone()
                };
                Matrix::from_rows(rows).map_err(|e| connection_error(e.into()))
            })
            .collect::<Result<_, _>>()?;
        PfaffianConnection::new(self.parameters.clone(), matrices).map_err(connection_error)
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
) -> Result<usize, FlowError> {
    if matrices.len() != parameters.len() {
        return Err(FlowError::InvalidInput(
            "one coefficient matrix is required per flow parameter".into(),
        ));
    }
    let mut order = None;
    for matrix in matrices {
        symrs_core::check_cancelled()?;
        let current = validate_flow_matrix(matrix)?;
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

fn connection_error(error: PfaffianError) -> FlowError {
    match error {
        PfaffianError::Cancelled(e)
        | PfaffianError::Matrix(RationalFunctionMatrixError::Cancelled(e)) => {
            FlowError::Cancelled(e)
        }
        PfaffianError::Rational(RationalFunctionError::ZeroDenominator)
        | PfaffianError::Matrix(RationalFunctionMatrixError::RationalFunction(
            RationalFunctionError::ZeroDenominator,
        )) => FlowError::Numerical("path segment maps through a coefficient pole".into()),
        PfaffianError::Rational(e)
        | PfaffianError::Matrix(RationalFunctionMatrixError::RationalFunction(e)) => {
            FlowError::Rational(e)
        }
        other => FlowError::InvalidInput(other.to_string()),
    }
}
