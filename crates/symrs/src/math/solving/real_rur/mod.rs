//! Certified rational univariate representations for finite radical ideals over Q.
//!
//! The solver builds the standard-monomial quotient basis, variable
//! multiplication operators, and the exact trace pairing. It accepts only
//! reduced zero-dimensional quotients, then searches deterministic forms
//! x₁ + k x₂ + k² x₃ + ... until powers span the quotient.

use std::{
    collections::BTreeMap,
    mem::size_of,
    time::{Duration, Instant},
};

use num_rational::BigRational;
use thiserror::Error;

use crate::math::{
    GroebnerBasis, GroebnerBasisError, GroebnerLimits, RealAlgebraic, RealAlgebraicError,
    RealAlgebraicLimits, real_roots_with_limits,
};
use crate::{Polynomial, Symbol};

use certificate::{verify_matrix_certificate, verify_original_generator_substitution};
use linear_algebra::{
    ExactWork, build_trace_form, characteristic_polynomial, columns_to_matrix, is_square_free,
    matrix_rank, matrix_trace, solve_square,
};
use monomial_basis::{leading_monomials, standard_monomials};
use quotient::{build_basis_multiplication_matrices, build_variable_matrices};
use roots::{fresh_parameter, select_coordinate_root, univariate_polynomial};
use separator::find_separator;

mod certificate;
mod linear_algebra;
mod monomial_basis;
mod quotient;
mod roots;
mod separator;

#[cfg(test)]
mod tests;

/// Explicit finite limits for rational-univariate solving.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RurLimits {
    /// Limits for reduced lexicographic Gröbner-basis computation.
    pub groebner: GroebnerLimits,
    /// Limits for real-root isolation and exact algebraic arithmetic.
    pub algebraic: RealAlgebraicLimits,
    /// Largest accepted quotient-vector-space dimension.
    pub max_quotient_dimension: usize,
    /// Largest leading-monomial bounding box enumerated for the quotient basis.
    pub max_standard_monomial_candidates: usize,
    /// Number of deterministic separating forms to try before returning inconclusive.
    pub max_separator_candidates: usize,
    /// Maximum number of exact rational scalar multiply-add operations.
    pub max_exact_operations: usize,
    /// Maximum number of returned real tuples.
    pub max_solutions: usize,
}

impl Default for RurLimits {
    fn default() -> Self {
        Self {
            groebner: GroebnerLimits::default(),
            algebraic: RealAlgebraicLimits::default(),
            max_quotient_dimension: 64,
            max_standard_monomial_candidates: 2_000_000,
            max_separator_candidates: 1_024,
            max_exact_operations: 50_000_000,
            max_solutions: 10_000,
        }
    }
}

/// A finite RUR work bound that was reached.
#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
pub enum RurResource {
    /// The quotient dimension exceeded the configured bound.
    #[error("quotient dimension")]
    QuotientDimension,
    /// The monomial box exceeded the configured enumeration bound.
    #[error("standard-monomial candidate count")]
    StandardMonomialCandidates,
    /// Exact rational linear algebra exceeded its operation bound.
    #[error("exact rational operation count")]
    ExactOperations,
    /// A quotient-algebra coefficient exceeded the Gröbner coefficient-bit bound.
    #[error("exact coefficient bit length")]
    CoefficientBits,
    /// The deterministic separator search exhausted its candidate bound.
    #[error("separating-form candidate count")]
    SeparatorCandidates,
    /// Exact interval refinement could not identify a coordinate root in time.
    #[error("coordinate-root separation refinement count")]
    CoordinateSeparation,
    /// More real solutions were found than the configured bound.
    #[error("real solution count")]
    Solutions,
}

/// Unsupported inputs, exact-algebra failures, or finite RUR work limits.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum RurError {
    /// A variable was declared more than once.
    #[error("variable {0} was declared more than once")]
    DuplicateVariable(String),
    /// A generator uses a symbol absent from the declared variable list.
    #[error("generator uses undeclared variable {0}")]
    UndeclaredVariable(String),
    /// The polynomial ideal has positive dimension.
    #[error("polynomial ideal is not zero-dimensional")]
    NonZeroDimensional,
    /// The finite quotient is not reduced and is outside the supported class.
    #[error(
        "zero-dimensional ideal is nonradical (quotient dimension {quotient_dimension}, trace-pairing rank {trace_pairing_rank})"
    )]
    NonRadicalIdeal {
        quotient_dimension: usize,
        trace_pairing_rank: usize,
    },
    /// The computation stopped at a finite explicit resource bound.
    #[error("RUR computation exceeded the {resource} limit ({limit})")]
    ResourceLimit { resource: RurResource, limit: u64 },
    /// Exact Gröbner-basis computation failed or reached its own limits.
    #[error(transparent)]
    Groebner(#[from] GroebnerBasisError),
    /// Exact algebraic root isolation or arithmetic failed or reached its limits.
    #[error(transparent)]
    RealAlgebraic(#[from] RealAlgebraicError),
    /// An exact quotient-algebra invariant was violated.
    #[error("RUR invariant failed: {0}")]
    InvariantViolation(&'static str),
}

/// Exact RUR certificate for a complete finite reduced quotient.
#[derive(Clone, Debug)]
pub struct RurCertificate {
    variables: Vec<Symbol>,
    parameter: Symbol,
    eliminant: Polynomial,
    coordinate_polynomials: Vec<Polynomial>,
    separator_coefficients: Vec<BigRational>,
    quotient_dimension: usize,
    trace_pairing_rank: usize,
    separating_candidate: usize,
}

impl RurCertificate {
    /// Variables in caller-declared order, matching coordinate polynomials.
    pub fn variables(&self) -> &[Symbol] {
        &self.variables
    }
    /// The univariate parameter used by the representation.
    pub fn parameter(&self) -> &Symbol {
        &self.parameter
    }
    /// The monic, square-free degree-d polynomial h(t).
    pub fn eliminant(&self) -> &Polynomial {
        &self.eliminant
    }
    /// Coordinate polynomials gᵢ(t), in variables() order.
    pub fn coordinate_polynomials(&self) -> &[Polynomial] {
        &self.coordinate_polynomials
    }
    /// Coefficients of t = c₁x₁ + ... + cₙxₙ in caller-declared variable order.
    pub fn separator_coefficients(&self) -> &[BigRational] {
        &self.separator_coefficients
    }
    /// Dimension d of Q[x₁,...,xₙ]/I and degree of h.
    pub fn quotient_dimension(&self) -> usize {
        self.quotient_dimension
    }
    /// Exact trace-pairing rank; it equals d for the supported radical class.
    pub fn trace_pairing_rank(&self) -> usize {
        self.trace_pairing_rank
    }
    /// Zero-based index of the selected t(k) in the deterministic search.
    pub fn separating_candidate(&self) -> usize {
        self.separating_candidate
    }
}

/// Timing and bounded-work counters from one completed exact solve.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct RurStatistics {
    /// Time spent computing the reduced lexicographic Gröbner basis.
    pub groebner_time: Duration,
    /// Time constructing the quotient basis, operators, and trace form.
    pub quotient_algebra_time: Duration,
    /// Time searching for a form whose Krylov powers span the quotient.
    pub separator_search_time: Duration,
    /// Time reconstructing and certifying h and the coordinate polynomials.
    pub univariate_reconstruction_time: Duration,
    /// Time isolating the real roots of h.
    pub root_isolation_time: Duration,
    /// Time recovering coordinates and checking original generators.
    pub coordinate_recovery_time: Duration,
    /// Total wall-clock time for the solve.
    pub total_time: Duration,
    /// Number of exact rational scalar multiply-add operations.
    pub exact_operations: usize,
    /// Number of candidate forms checked, including the selected form.
    pub separator_candidates: usize,
    /// Dimension of the finite quotient.
    pub quotient_dimension: usize,
    /// Rank of the exact trace pairing.
    pub trace_pairing_rank: usize,
    /// Structural matrix-storage estimate; BigInt limbs and allocator overhead are excluded.
    pub estimated_peak_bytes: usize,
}

/// Complete distinct real solutions and their exact quotient certificate.
#[derive(Clone, Debug)]
pub struct RurSolutionSet {
    variables: Vec<Symbol>,
    solutions: Vec<Vec<RealAlgebraic>>,
    unit_ideal: bool,
    certificate: Option<RurCertificate>,
    statistics: RurStatistics,
}

impl RurSolutionSet {
    /// Variables in caller-declared order.
    pub fn variables(&self) -> &[Symbol] {
        &self.variables
    }
    /// Complete, distinct real tuples in increasing parameter-root order.
    pub fn solutions(&self) -> &[Vec<RealAlgebraic>] {
        &self.solutions
    }
    /// Whether the ideal is the unit ideal; a proper empty real set returns false.
    pub fn is_unit_ideal(&self) -> bool {
        self.unit_ideal
    }
    /// Certified RUR, absent only for the unit ideal.
    pub fn certificate(&self) -> Option<&RurCertificate> {
        self.certificate.as_ref()
    }
    /// Stage timings and exact-work counters.
    pub fn statistics(&self) -> &RurStatistics {
        &self.statistics
    }
}

/// Solves a zero-dimensional radical polynomial ideal over Q with a certified RUR.
///
/// Output tuples preserve the declared variable order. A unit ideal returns an
/// empty set with its unit flag set. Positive-dimensional and nonradical ideals,
/// and bounded-search failures, are distinguished; partial sets are never returned.
pub fn solve_real_polynomial_system_rur(
    generators: &[Polynomial],
    variables: &[Symbol],
) -> Result<RurSolutionSet, RurError> {
    solve_real_polynomial_system_rur_with_limits(generators, variables, RurLimits::default())
}

/// Solves a system using caller-selected finite RUR and algebraic limits.
pub fn solve_real_polynomial_system_rur_with_limits(
    generators: &[Polynomial],
    variables: &[Symbol],
    limits: RurLimits,
) -> Result<RurSolutionSet, RurError> {
    let started = Instant::now();
    validate_input(generators, variables, limits)?;
    let groebner_started = Instant::now();
    let basis = GroebnerBasis::compute_with_limits(generators.iter().cloned(), limits.groebner)?;
    let groebner_time = groebner_started.elapsed();
    if basis.is_unit_ideal() {
        return Ok(RurSolutionSet {
            variables: variables.to_vec(),
            solutions: Vec::new(),
            unit_ideal: true,
            certificate: None,
            statistics: RurStatistics {
                groebner_time,
                total_time: started.elapsed(),
                ..RurStatistics::default()
            },
        });
    }
    let mut ordered_variables = variables.to_vec();
    ordered_variables.sort_unstable();
    let quotient_started = Instant::now();
    let leading = leading_monomials(&basis, &ordered_variables)?;
    let monomials = standard_monomials(&leading, ordered_variables.len(), limits)?;
    let dimension = monomials.len();
    let mut work = ExactWork::new(limits);

    let indices = monomials
        .iter()
        .cloned()
        .enumerate()
        .map(|(i, m)| (m, i))
        .collect::<BTreeMap<_, _>>();
    let variable_matrices =
        build_variable_matrices(&basis, &ordered_variables, &monomials, &indices, &mut work)?;
    let basis_matrices =
        build_basis_multiplication_matrices(&monomials, &indices, &variable_matrices, &mut work)?;
    let trace_vector = basis_matrices.iter().map(matrix_trace).collect::<Vec<_>>();
    let trace_form = build_trace_form(&basis_matrices, &trace_vector, &mut work)?;
    let trace_pairing_rank = matrix_rank(trace_form, &mut work)?;
    let quotient_algebra_time = quotient_started.elapsed();
    if trace_pairing_rank != dimension {
        return Err(RurError::NonRadicalIdeal {
            quotient_dimension: dimension,
            trace_pairing_rank,
        });
    }

    let separator_started = Instant::now();
    let separator = find_separator(&variable_matrices, &mut work)?;
    let separator_search_time = separator_started.elapsed();
    let separator_candidates = separator.candidate + 1;

    let reconstruction_started = Instant::now();
    let characteristic = characteristic_polynomial(&separator.matrix, &mut work)?;
    if characteristic != separator.minimal_polynomial {
        return Err(RurError::InvariantViolation(
            "cyclic minimal polynomial differs from the characteristic polynomial",
        ));
    }
    if !is_square_free(&characteristic, &mut work)? {
        return Err(RurError::InvariantViolation(
            "a separator in a reduced quotient has a nonsquare-free eliminant",
        ));
    }
    let parameter = fresh_parameter(variables);
    let eliminant = univariate_polynomial(&parameter, &characteristic);
    let krylov = columns_to_matrix(&separator.powers[..dimension], dimension);
    let mut coordinate_coefficients_sorted = Vec::with_capacity(ordered_variables.len());
    for variable_matrix in &variable_matrices {
        let rhs = variable_matrix
            .iter()
            .map(|row| row[0].clone())
            .collect::<Vec<_>>();
        let coefficients = solve_square(&krylov, &rhs, &mut work)?.ok_or(
            RurError::InvariantViolation("a certified Krylov matrix became singular"),
        )?;
        coordinate_coefficients_sorted.push(coefficients);
    }
    verify_matrix_certificate(
        &separator.matrix,
        &variable_matrices,
        &characteristic,
        &coordinate_coefficients_sorted,
        &mut work,
    )?;
    let coordinate_polynomials_sorted = coordinate_coefficients_sorted
        .iter()
        .map(|coefficients| univariate_polynomial(&parameter, coefficients))
        .collect::<Vec<_>>();
    let sorted_positions = ordered_variables
        .iter()
        .enumerate()
        .map(|(i, v)| (v, i))
        .collect::<BTreeMap<_, _>>();
    let coordinate_polynomials = variables
        .iter()
        .map(|v| coordinate_polynomials_sorted[sorted_positions[v]].clone())
        .collect::<Vec<_>>();
    let univariate_reconstruction_time = reconstruction_started.elapsed();

    let roots_started = Instant::now();
    let roots = real_roots_with_limits(&eliminant, limits.algebraic)?;
    let root_isolation_time = roots_started.elapsed();
    if roots.len() > limits.max_solutions {
        return Err(resource_error(RurResource::Solutions, limits.max_solutions));
    }

    let coordinate_started = Instant::now();
    let coordinate_roots = variable_matrices
        .iter()
        .map(|matrix| {
            let polynomial =
                univariate_polynomial(&parameter, &characteristic_polynomial(matrix, &mut work)?);
            real_roots_with_limits(&polynomial, limits.algebraic).map_err(RurError::from)
        })
        .collect::<Result<Vec<_>, _>>()?;
    verify_original_generator_substitution(
        generators,
        &ordered_variables,
        &coordinate_coefficients_sorted,
        &characteristic,
        &mut work,
    )?;
    let mut solutions = Vec::with_capacity(roots.len());
    for root in &roots {
        let mut parameter_root = root.clone();
        let mut sorted_tuple = Vec::with_capacity(ordered_variables.len());
        for (coefficients, candidate_roots) in
            coordinate_coefficients_sorted.iter().zip(&coordinate_roots)
        {
            sorted_tuple.push(select_coordinate_root(
                coefficients,
                candidate_roots,
                &mut parameter_root,
                limits.algebraic,
            )?);
        }
        solutions.push(
            variables
                .iter()
                .map(|v| sorted_tuple[sorted_positions[v]].clone())
                .collect(),
        );
    }
    let coordinate_recovery_time = coordinate_started.elapsed();
    let certificate = RurCertificate {
        variables: variables.to_vec(),
        parameter,
        eliminant,
        coordinate_polynomials,
        separator_coefficients: variables
            .iter()
            .map(|variable| separator.coefficients[sorted_positions[variable]].clone())
            .collect(),
        quotient_dimension: dimension,
        trace_pairing_rank,
        separating_candidate: separator.candidate,
    };
    let statistics = RurStatistics {
        groebner_time,
        quotient_algebra_time,
        separator_search_time,
        univariate_reconstruction_time,
        root_isolation_time,
        coordinate_recovery_time,
        total_time: started.elapsed(),
        exact_operations: work.operations,
        separator_candidates,
        quotient_dimension: dimension,
        trace_pairing_rank,
        estimated_peak_bytes: estimated_matrix_storage_bytes(dimension, ordered_variables.len()),
    };
    Ok(RurSolutionSet {
        variables: variables.to_vec(),
        solutions,
        unit_ideal: false,
        certificate: Some(certificate),
        statistics,
    })
}

fn validate_input(
    generators: &[Polynomial],
    variables: &[Symbol],
    limits: RurLimits,
) -> Result<(), RurError> {
    for (index, variable) in variables.iter().enumerate() {
        if variables[..index].contains(variable) {
            return Err(RurError::DuplicateVariable(variable.name().to_owned()));
        }
    }
    for generator in generators {
        for variable in generator.variables() {
            if !variables.contains(variable) {
                return Err(RurError::UndeclaredVariable(variable.name().to_owned()));
            }
        }
    }
    if variables.len() > limits.groebner.max_variables {
        return Err(GroebnerBasisError::ResourceLimit {
            resource: crate::math::GroebnerResource::Variables,
            limit: u64::try_from(limits.groebner.max_variables).unwrap_or(u64::MAX),
        }
        .into());
    }
    Ok(())
}

fn estimated_matrix_storage_bytes(dimension: usize, variables: usize) -> usize {
    dimension
        .saturating_mul(dimension)
        .saturating_mul(dimension.saturating_add(variables).saturating_add(3))
        .saturating_mul(size_of::<BigRational>())
}
fn resource_error(resource: RurResource, limit: usize) -> RurError {
    RurError::ResourceLimit {
        resource,
        limit: u64::try_from(limit).unwrap_or(u64::MAX),
    }
}
