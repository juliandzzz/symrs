//! Certified rational univariate representations for finite ideals over Q.
//!
//! The solver builds the standard-monomial quotient basis, variable
//! multiplication operators, and the exact trace pairing. Reconstruction
//! uses a reduced zero-dimensional quotient and searches deterministic forms
//! x₁ + k x₂ + k² x₃ + ... until powers span the quotient.

use std::{
    collections::BTreeMap,
    mem::size_of,
    time::{Duration, Instant},
};

use num_rational::BigRational;
use symrs_algebra::{
    AlgExtElem,
    commutative::{CommutativeAlgebraError, RadicalLimits, zero_dimensional_radical_with_limits},
    ideals::{ModuleIdealError, ModuleIdealLimits, PolynomialIdeal},
};
use thiserror::Error;

use crate::math::{
    GroebnerBasis, GroebnerBasisError, GroebnerLimits, RealAlgebraic, RealAlgebraicError,
    RealAlgebraicLimits, real_roots_with_limits,
};
use crate::{Polynomial, Symbol};

use algebraic_roots::{AlgebraicRootsError, algebraic_roots};

use certificate::{
    fresh_parameter, select_coordinate_root, univariate_polynomial, verify_matrix_certificate,
    verify_original_generator_substitution,
};
use linear_algebra::{
    ExactWork, Matrix, build_trace_form, characteristic_polynomial, columns_to_matrix,
    is_square_free, matrix_rank, matrix_trace, solve_square,
};
use quotient::{
    build_basis_multiplication_matrices, build_variable_matrices, find_separator,
    leading_monomials, standard_monomials,
};

pub mod algebraic_roots;
mod certificate;
mod linear_algebra;
mod quotient;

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
    /// Maximum number of returned tuples.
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
    /// More solutions were found than the configured bound.
    #[error("solution count")]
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
    /// Exact complex-domain root construction failed or reached its limits.
    #[error(transparent)]
    AlgebraicRoots(#[from] AlgebraicRootsError),
    /// An exact polynomial ideal could not be constructed.
    #[error(transparent)]
    Ideal(#[from] ModuleIdealError),
    /// Exact radicalization failed or reached its limits.
    #[error(transparent)]
    Radical(#[from] CommutativeAlgebraError),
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
    solve_real(generators, variables, limits, RadicalPolicy::RequireReduced)
}

/// Solves for distinct real points of a zero-dimensional rational ideal.
/// Unlike strict RUR, this also accepts nonreduced systems.
pub fn solve_distinct_real_polynomial_system(
    generators: &[Polynomial],
    variables: &[Symbol],
) -> Result<RurSolutionSet, RurError> {
    solve_real(
        generators,
        variables,
        RurLimits::default(),
        RadicalPolicy::Reduce,
    )
}

/// Solves for all distinct complex points of a zero-dimensional rational ideal.
/// Coordinates share the certified number field of the separating root.
pub fn solve_algebraic_polynomial_system(
    generators: &[Polynomial],
    variables: &[Symbol],
) -> Result<Vec<Vec<AlgExtElem>>, RurError> {
    let limits = RurLimits::default();
    let (data, _, _) = reconstruct(generators, variables, limits, RadicalPolicy::Reduce)?;
    let Some(data) = data else {
        return Ok(Vec::new());
    };
    let roots = algebraic_roots(data.certificate.eliminant(), data.certificate.parameter())?;
    if roots.len() > limits.max_solutions {
        return Err(resource_error(RurResource::Solutions, limits.max_solutions));
    }
    Ok(roots
        .into_iter()
        .map(|root| {
            data.positions
                .iter()
                .map(|&position| {
                    root.field()
                        .from_coefficients(data.coefficients[position].iter().cloned())
                })
                .collect()
        })
        .collect())
}

fn solve_real(
    generators: &[Polynomial],
    variables: &[Symbol],
    limits: RurLimits,
    policy: RadicalPolicy,
) -> Result<RurSolutionSet, RurError> {
    let started = Instant::now();
    let (data, mut statistics, mut work) = reconstruct(generators, variables, limits, policy)?;
    let Some(data) = data else {
        statistics.total_time = started.elapsed();
        return Ok(RurSolutionSet {
            variables: variables.to_vec(),
            solutions: Vec::new(),
            unit_ideal: true,
            certificate: None,
            statistics,
        });
    };
    let roots_started = Instant::now();
    let roots = real_roots_with_limits(data.certificate.eliminant(), limits.algebraic)?;
    statistics.root_isolation_time = roots_started.elapsed();
    if roots.len() > limits.max_solutions {
        return Err(resource_error(RurResource::Solutions, limits.max_solutions));
    }

    let coordinate_started = Instant::now();
    let coordinate_roots = data
        .matrices
        .iter()
        .map(|matrix| {
            let polynomial = univariate_polynomial(
                data.certificate.parameter(),
                &characteristic_polynomial(matrix, &mut work)?,
            );
            real_roots_with_limits(&polynomial, limits.algebraic).map_err(RurError::from)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut solutions = Vec::with_capacity(roots.len());
    for mut parameter_root in roots {
        let sorted_tuple = data
            .coefficients
            .iter()
            .zip(&coordinate_roots)
            .map(|(coefficients, candidates)| {
                select_coordinate_root(
                    coefficients,
                    candidates,
                    &mut parameter_root,
                    limits.algebraic,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        solutions.push(
            data.positions
                .iter()
                .map(|&index| sorted_tuple[index].clone())
                .collect(),
        );
    }
    statistics.coordinate_recovery_time = coordinate_started.elapsed();
    statistics.total_time = started.elapsed();
    statistics.exact_operations = work.operations;
    Ok(RurSolutionSet {
        variables: variables.to_vec(),
        solutions,
        unit_ideal: false,
        certificate: Some(data.certificate),
        statistics,
    })
}

#[derive(Clone, Copy)]
enum RadicalPolicy {
    RequireReduced,
    Reduce,
}

struct Reconstruction {
    certificate: RurCertificate,
    matrices: Vec<Matrix>,
    coefficients: Vec<Vec<BigRational>>,
    positions: Vec<usize>,
}

fn reconstruct(
    generators: &[Polynomial],
    variables: &[Symbol],
    limits: RurLimits,
    policy: RadicalPolicy,
) -> Result<(Option<Reconstruction>, RurStatistics, ExactWork), RurError> {
    validate_input(generators, variables, limits)?;
    let groebner_started = Instant::now();
    let basis = GroebnerBasis::compute_with_limits(generators.iter().cloned(), limits.groebner)?;
    let mut statistics = RurStatistics {
        groebner_time: groebner_started.elapsed(),
        ..Default::default()
    };
    let mut work = ExactWork::new(limits);
    let data = if basis.is_unit_ideal() {
        None
    } else {
        let mut ordered_variables = variables.to_vec();
        ordered_variables.sort_unstable();
        let reduced =
            match reconstruct_quotient(&basis, &ordered_variables, &mut work, &mut statistics) {
                Err(RurError::NonRadicalIdeal { .. })
                    if matches!(policy, RadicalPolicy::Reduce) =>
                {
                    let ideal_limits = ModuleIdealLimits {
                        groebner: limits.groebner,
                        ..Default::default()
                    };
                    let started = Instant::now();
                    let ideal = PolynomialIdeal::new_with_limits(
                        generators.iter().cloned(),
                        variables.iter().cloned(),
                        ideal_limits,
                    )?;
                    let radical = zero_dimensional_radical_with_limits(
                        &ideal,
                        RadicalLimits::new(ideal_limits, limits.max_quotient_dimension),
                    )?;
                    statistics.groebner_time += started.elapsed();
                    reconstruct_quotient(
                        radical.basis(),
                        &ordered_variables,
                        &mut work,
                        &mut statistics,
                    )?
                }
                outcome => outcome?,
            };
        Some(verify_reconstruction(
            reduced,
            generators,
            variables,
            &ordered_variables,
            &mut work,
            &mut statistics,
        )?)
    };
    Ok((data, statistics, work))
}

fn reconstruct_quotient(
    basis: &GroebnerBasis,
    ordered_variables: &[Symbol],
    work: &mut ExactWork,
    statistics: &mut RurStatistics,
) -> Result<Vec<Matrix>, RurError> {
    let started = Instant::now();
    let leading = leading_monomials(basis, ordered_variables)?;
    let monomials = standard_monomials(&leading, ordered_variables.len(), work.limits)?;
    let dimension = monomials.len();
    let indices = monomials
        .iter()
        .cloned()
        .enumerate()
        .map(|(i, m)| (m, i))
        .collect::<BTreeMap<_, _>>();
    let matrices = build_variable_matrices(basis, ordered_variables, &monomials, &indices, work)?;
    let basis_matrices =
        build_basis_multiplication_matrices(&monomials, &indices, &matrices, work)?;
    let trace_vector = basis_matrices.iter().map(matrix_trace).collect::<Vec<_>>();
    let trace_form = build_trace_form(&basis_matrices, &trace_vector, work)?;
    let rank = matrix_rank(trace_form, work)?;
    statistics.quotient_algebra_time += started.elapsed();
    statistics.estimated_peak_bytes =
        statistics
            .estimated_peak_bytes
            .max(estimated_matrix_storage_bytes(
                dimension,
                ordered_variables.len(),
            ));
    if rank != dimension {
        return Err(RurError::NonRadicalIdeal {
            quotient_dimension: dimension,
            trace_pairing_rank: rank,
        });
    }
    statistics.quotient_dimension = dimension;
    statistics.trace_pairing_rank = rank;
    Ok(matrices)
}

fn verify_reconstruction(
    matrices: Vec<Matrix>,
    generators: &[Polynomial],
    variables: &[Symbol],
    ordered_variables: &[Symbol],
    work: &mut ExactWork,
    statistics: &mut RurStatistics,
) -> Result<Reconstruction, RurError> {
    let dimension = statistics.quotient_dimension;
    let separator_started = Instant::now();
    let separator = find_separator(&matrices, work)?;
    statistics.separator_search_time = separator_started.elapsed();
    statistics.separator_candidates = separator.candidate + 1;

    let reconstruction_started = Instant::now();
    let characteristic = characteristic_polynomial(&separator.matrix, work)?;
    if characteristic != separator.minimal_polynomial {
        return Err(RurError::InvariantViolation(
            "cyclic minimal polynomial differs from the characteristic polynomial",
        ));
    }
    if !is_square_free(&characteristic, work)? {
        return Err(RurError::InvariantViolation(
            "a separator in a reduced quotient has a nonsquare-free eliminant",
        ));
    }
    let parameter = fresh_parameter(variables);
    let eliminant = univariate_polynomial(&parameter, &characteristic);
    let krylov = columns_to_matrix(&separator.powers[..dimension], dimension);
    let mut coefficients = Vec::with_capacity(ordered_variables.len());
    for variable_matrix in &matrices {
        let rhs = variable_matrix
            .iter()
            .map(|row| row[0].clone())
            .collect::<Vec<_>>();
        let coordinate = solve_square(&krylov, &rhs, work)?.ok_or(RurError::InvariantViolation(
            "a certified Krylov matrix became singular",
        ))?;
        coefficients.push(coordinate);
    }
    verify_matrix_certificate(
        &separator.matrix,
        &matrices,
        &characteristic,
        &coefficients,
        work,
    )?;
    verify_original_generator_substitution(
        generators,
        ordered_variables,
        &coefficients,
        &characteristic,
        work,
    )?;
    let positions: Vec<_> = variables
        .iter()
        .map(|variable| {
            ordered_variables
                .binary_search(variable)
                .expect("same coordinate set")
        })
        .collect();
    let certificate = RurCertificate {
        variables: variables.to_vec(),
        coordinate_polynomials: positions
            .iter()
            .map(|&i| univariate_polynomial(&parameter, &coefficients[i]))
            .collect(),
        parameter,
        eliminant,
        separator_coefficients: positions
            .iter()
            .map(|&i| separator.coefficients[i].clone())
            .collect(),
        quotient_dimension: dimension,
        trace_pairing_rank: statistics.trace_pairing_rank,
        separating_candidate: separator.candidate,
    };
    statistics.univariate_reconstruction_time = reconstruction_started.elapsed();
    Ok(Reconstruction {
        certificate,
        matrices,
        coefficients,
        positions,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Expr;
    use num_traits::{One, Zero};
    use std::cmp::Ordering;
    fn polynomial(expression: Expr) -> Polynomial {
        Polynomial::from_expr(&expression).expect("test expression is polynomial")
    }
    fn var(name: &str) -> Expr {
        Expr::symbol(name)
    }
    fn pow(name: &str, exponent: u32) -> Expr {
        Expr::pow(var(name), exponent).expect("nonnegative exponent")
    }
    fn sum(terms: impl IntoIterator<Item = Expr>) -> Expr {
        Expr::add(terms)
    }
    fn solve(generators: &[Polynomial], variables: &[&str]) -> Result<RurSolutionSet, RurError> {
        let variables = variables
            .iter()
            .copied()
            .map(Symbol::new)
            .collect::<Vec<_>>();
        solve_real_polynomial_system_rur(generators, &variables)
    }

    #[test]
    fn complex_domain_solve_keeps_irrational_and_nonreal_points_of_finite_systems() {
        let variables = [Symbol::new("y"), Symbol::new("x")];
        let diagonal = polynomial(sum([var("y"), Expr::mul([Expr::integer(-1), var("x")])]));
        for constant in [-2, 1] {
            let generators = [
                polynomial(sum([pow("x", 2), Expr::integer(constant)])),
                diagonal.clone(),
            ];
            let rows = solve_algebraic_polynomial_system(&generators, &variables).unwrap();
            assert_eq!(rows.len(), 2);
            assert_ne!(rows[0][0].to_expr(), rows[1][0].to_expr());
            for row in rows {
                assert!(row[0].sub(&row[1]).unwrap().is_zero());
                assert!(
                    row[0]
                        .pow(2)
                        .unwrap()
                        .add(
                            &row[0]
                                .field()
                                .from_rational(BigRational::from_integer(constant.into()))
                        )
                        .unwrap()
                        .is_zero()
                );
            }
        }
    }

    #[test]
    fn distinct_real_solver_radicalizes_a_nonreduced_quotient() {
        let variables = [Symbol::new("x"), Symbol::new("y")];
        let generators = [
            polynomial(pow("x", 2)),
            polynomial(sum([var("y"), Expr::mul([Expr::integer(-1), var("x")])])),
        ];
        let points = solve_distinct_real_polynomial_system(&generators, &variables).unwrap();
        assert!(matches!(points.solutions(), [row] if row.iter().all(RealAlgebraic::is_zero)));
        assert!(matches!(
            solve_real_polynomial_system_rur(&generators, &variables),
            Err(RurError::NonRadicalIdeal { .. })
        ));
    }

    #[test]
    fn solves_coupled_rational_and_irrational_systems_exactly() {
        let x = var("x");
        let y = var("y");
        let sum5 = polynomial(sum([pow("x", 2), pow("y", 2), Expr::integer(-5)]));
        let product2 = polynomial(sum([Expr::mul([x.clone(), y.clone()]), Expr::integer(-2)]));
        let rational = solve(&[sum5, product2], &["x", "y"]).expect("finite radical system");
        assert_eq!(rational.solutions().len(), 4);
        assert_eq!(rational.certificate().unwrap().quotient_dimension(), 4);
        assert_eq!(rational.certificate().unwrap().trace_pairing_rank(), 4);
        let sum3 = polynomial(sum([pow("x", 2), pow("y", 2), Expr::integer(-3)]));
        let product1 = polynomial(sum([Expr::mul([x, y]), Expr::integer(-1)]));
        let irrational = solve(&[sum3, product1], &["x", "y"]).expect("finite irrational system");
        assert_eq!(irrational.solutions().len(), 4);
        assert!(
            irrational.solutions().iter().flatten().any(|v| v
                .defining_polynomial()
                .terms()
                .count()
                > 2)
        );
    }

    #[test]
    fn finds_later_separator_and_preserves_declared_variable_order() {
        let generators = [
            polynomial(sum([pow("x", 2), Expr::integer(-1)])),
            polynomial(sum([pow("y", 2), Expr::integer(-1)])),
            polynomial(sum([
                var("z"),
                Expr::mul([Expr::integer(-1), var("x")]),
                Expr::mul([Expr::integer(-1), var("y")]),
            ])),
        ];
        let variables = [Symbol::new("z"), Symbol::new("x"), Symbol::new("y")];
        let result = solve_real_polynomial_system_rur(&generators, &variables).unwrap();
        assert_eq!(result.certificate().unwrap().separating_candidate(), 2);
        assert_eq!(result.variables(), variables);
        assert_eq!(result.solutions().len(), 4);
        let two = RealAlgebraic::from_rational(BigRational::from_integer(2.into())).unwrap();
        let minus_two =
            RealAlgebraic::from_rational(BigRational::from_integer((-2).into())).unwrap();
        let zero = RealAlgebraic::from_rational(BigRational::zero()).unwrap();
        for tuple in result.solutions() {
            assert!(
                tuple[0].equals(&two).unwrap()
                    || tuple[0].equals(&minus_two).unwrap()
                    || tuple[0].equals(&zero).unwrap()
            );
        }
    }

    #[test]
    fn solves_the_quadratic_rational_linear_back_substitution_system() {
        let generators = [
            polynomial(sum([pow("x", 2), Expr::integer(-2)])),
            polynomial(sum([
                var("y"),
                Expr::mul([Expr::integer(-1), var("x")]),
                Expr::integer(-1),
            ])),
        ];
        let result = solve(&generators, &["x", "y"]).unwrap();
        assert_eq!(result.solutions().len(), 2);
        let one = RealAlgebraic::from_rational(BigRational::one()).unwrap();
        for tuple in result.solutions() {
            assert!(
                tuple[0]
                    .multiply(&tuple[0])
                    .unwrap()
                    .equals(
                        &RealAlgebraic::from_rational(BigRational::from_integer(2.into())).unwrap()
                    )
                    .unwrap()
            );
            assert!(tuple[0].add(&one).unwrap().equals(&tuple[1]).unwrap());
        }
    }

    #[test]
    fn classifies_nonradical_positive_dimensional_unit_and_complex_only_inputs() {
        let repeated = polynomial(sum([pow("x", 2)]));
        assert!(matches!(
            solve(&[repeated], &["x"]),
            Err(RurError::NonRadicalIdeal {
                quotient_dimension: 2,
                trace_pairing_rank: 1
            })
        ));
        let positive = polynomial(Expr::mul([var("x"), var("y")]));
        assert!(matches!(
            solve(&[positive], &["x", "y"]),
            Err(RurError::NonZeroDimensional)
        ));
        let no_real = polynomial(sum([pow("x", 2), Expr::integer(1)]));
        let empty = solve(&[no_real], &["x"]).unwrap();
        assert!(empty.solutions().is_empty());
        assert!(!empty.is_unit_ideal());
        let unit = solve(
            &[
                polynomial(var("x")),
                polynomial(sum([var("x"), Expr::integer(-1)])),
            ],
            &["x"],
        )
        .unwrap();
        assert!(unit.solutions().is_empty());
        assert!(unit.is_unit_ideal());
        let no_real_curve = polynomial(sum([pow("x", 2), pow("y", 2), Expr::integer(1)]));
        assert!(matches!(
            solve(&[no_real_curve], &["x", "y"]),
            Err(RurError::NonZeroDimensional)
        ));
    }

    #[test]
    fn handles_rational_scaling_redundancy_and_generator_reordering() {
        let scaled = polynomial(sum([
            Expr::mul([Expr::rational(2, 3).unwrap(), pow("x", 2)]),
            Expr::rational(-4, 3).unwrap(),
        ]));
        let redundant = polynomial(sum([pow("x", 2), Expr::integer(-2)]));
        let first = solve(&[scaled.clone(), redundant.clone()], &["x"]).unwrap();
        let second = solve(&[redundant, scaled], &["x"]).unwrap();
        assert_eq!(first.solutions().len(), 2);
        for (left, right) in first.solutions().iter().zip(second.solutions()) {
            assert!(left[0].equals(&right[0]).unwrap());
        }
    }

    #[test]
    fn finite_search_failure_is_resource_exhaustion_not_nonradicality() {
        let generators = [
            polynomial(sum([pow("x", 2), Expr::integer(-1)])),
            polynomial(sum([pow("y", 2), Expr::integer(-1)])),
            polynomial(sum([
                var("z"),
                Expr::mul([Expr::integer(-1), var("x")]),
                Expr::mul([Expr::integer(-1), var("y")]),
            ])),
        ];
        let variables = [Symbol::new("x"), Symbol::new("y"), Symbol::new("z")];
        let limits = RurLimits {
            max_separator_candidates: 1,
            ..RurLimits::default()
        };
        assert!(matches!(
            solve_real_polynomial_system_rur_with_limits(&generators, &variables, limits),
            Err(RurError::ResourceLimit {
                resource: RurResource::SeparatorCandidates,
                limit: 1
            })
        ));
    }

    #[test]
    fn zero_variable_quotient_is_the_single_empty_tuple() {
        let result = solve_real_polynomial_system_rur(&[], &[]).unwrap();
        assert_eq!(result.solutions().len(), 1);
        assert!(result.solutions()[0].is_empty());
        assert_eq!(result.certificate().unwrap().quotient_dimension(), 1);
    }

    #[test]
    fn coordinate_roots_are_ordered_by_parameter() {
        let system = polynomial(sum([pow("x", 2), Expr::integer(-2)]));
        let result = solve_real_polynomial_system_rur(&[system], &[Symbol::new("x")]).unwrap();
        assert_eq!(result.solutions().len(), 2);
        assert_eq!(
            result.solutions()[0][0]
                .compare(&result.solutions()[1][0])
                .unwrap(),
            Ordering::Less
        );
    }
}
