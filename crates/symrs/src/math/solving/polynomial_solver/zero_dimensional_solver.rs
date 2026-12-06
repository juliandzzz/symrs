//! Bounded exact solving for supported zero-dimensional real polynomial systems.
//!
//! This facade reuses the reduced-ideal RUR and triangular solvers. It also
//! tries bounded variable renamings for nonradical systems whose lexicographic
//! triangular form becomes solvable after changing the elimination order.

use std::collections::BTreeMap;

use num_rational::BigRational;
use num_traits::Zero;
use thiserror::Error;

use crate::math::{
    GroebnerBasisError, RealAlgebraic, RealAlgebraicError, RealAlgebraicLimits,
    RealPolynomialSolveError, RealPolynomialSolverLimits, RurError, RurLimits,
    solve_real_polynomial_system_rur_with_limits, solve_real_polynomial_system_with_limits,
};
use crate::polynomial::Monomial;
use crate::{Polynomial, Symbol};

/// Finite work bounds for the unified zero-dimensional solver.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ZeroDimensionalSolverLimits {
    /// Limits for the triangular backend and its exact residual certification.
    pub triangular: RealPolynomialSolverLimits,
    /// Limits for the RUR backend.
    pub rur: RurLimits,
    /// Maximum number of alternative variable orders tried after the caller's
    /// natural symbol order. Exhausting this bound is reported as a resource
    /// outcome, not as an unsupported system.
    pub max_alternative_variable_orderings: usize,
}

impl Default for ZeroDimensionalSolverLimits {
    fn default() -> Self {
        Self {
            triangular: RealPolynomialSolverLimits::default(),
            rur: RurLimits::default(),
            max_alternative_variable_orderings: 24,
        }
    }
}

/// A completed backend path.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ZeroDimensionalSolverMethod {
    /// The existing triangular backend solved the input in its natural order.
    Triangular,
    /// The existing rational-univariate backend solved the reduced ideal.
    RationalUnivariate,
    /// A renamed variable order enabled the existing triangular backend.
    ReorderedTriangular {
        /// Total triangular orders attempted, including the natural order.
        orderings_tried: usize,
    },
}

/// Exact residual value for one original input equation.
#[derive(Clone, Debug)]
pub struct EquationResidualCertificate {
    equation_index: usize,
    residual: RealAlgebraic,
}

impl EquationResidualCertificate {
    /// Zero-based index in the original generator list.
    pub fn equation_index(&self) -> usize {
        self.equation_index
    }

    /// Exact algebraic value of this equation at the reported point.
    pub fn residual(&self) -> &RealAlgebraic {
        &self.residual
    }
}

/// A real solution with exact coordinate and per-equation residual certificates.
#[derive(Clone, Debug)]
pub struct VerifiedRealSolution {
    coordinates: Vec<RealAlgebraic>,
    residuals: Vec<EquationResidualCertificate>,
}

impl VerifiedRealSolution {
    /// Exact coordinates in the caller-declared variable order.
    pub fn coordinates(&self) -> &[RealAlgebraic] {
        &self.coordinates
    }

    /// Exact residual certificates, one per original input equation.
    pub fn residual_certificates(&self) -> &[EquationResidualCertificate] {
        &self.residuals
    }

    /// Whether every stored exact residual is zero.
    pub fn equations_are_verified(&self) -> bool {
        self.residuals
            .iter()
            .all(|certificate| certificate.residual.is_zero())
    }

    /// Rechecks each coordinate's isolating interval and each exact residual.
    pub fn verify_certificates_with_limits(
        &self,
        limits: RealAlgebraicLimits,
    ) -> Result<(), RealAlgebraicError> {
        for coordinate in &self.coordinates {
            coordinate.verify_certificate_with_limits(limits)?;
        }
        for (index, certificate) in self.residuals.iter().enumerate() {
            if certificate.equation_index != index {
                return Err(RealAlgebraicError::InvariantViolation(
                    "equation residual certificates are not in generator order",
                ));
            }
            certificate
                .residual
                .verify_certificate_with_limits(limits)?;
            if !certificate.residual.is_zero() {
                return Err(RealAlgebraicError::InvariantViolation(
                    "an input equation residual is nonzero",
                ));
            }
        }
        Ok(())
    }
}

/// Complete, distinct real solutions for a supported zero-dimensional system.
#[derive(Clone, Debug)]
pub struct ZeroDimensionalSolutionSet {
    variables: Vec<Symbol>,
    solutions: Vec<VerifiedRealSolution>,
    unit_ideal: bool,
    method: ZeroDimensionalSolverMethod,
}

impl ZeroDimensionalSolutionSet {
    /// Variables in the caller-declared order.
    pub fn variables(&self) -> &[Symbol] {
        &self.variables
    }

    /// Complete distinct real solutions in deterministic backend order.
    pub fn solutions(&self) -> &[VerifiedRealSolution] {
        &self.solutions
    }

    /// Whether the original generators form the unit ideal.
    pub fn is_unit_ideal(&self) -> bool {
        self.unit_ideal
    }

    /// Backend path that completed the solve.
    pub fn method(&self) -> ZeroDimensionalSolverMethod {
        self.method
    }
}

/// Why a finite system did not fit either supported solver path.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ZeroDimensionalUnsupported {
    /// The ideal was nonradical and no tried variable order had a supported
    /// triangular form. Radical zero-dimensional ideals are handled by RUR.
    NoSupportedTriangularOrdering,
}

/// Resource bound reached without returning a partial solution set.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum ZeroDimensionalResourceError {
    /// The configured alternative-ordering search limit was reached.
    #[error("alternative variable-ordering search limit ({limit})")]
    VariableOrderings {
        /// Configured maximum number of alternative orders.
        limit: usize,
    },
    /// A triangular backend resource bound was reached.
    #[error("triangular backend: {0}")]
    Triangular(RealPolynomialSolveError),
    /// An RUR backend resource bound was reached.
    #[error("RUR backend: {0}")]
    Rur(RurError),
    /// Exact certificate verification reached a real-algebraic resource bound.
    #[error("residual certificate: {0}")]
    Certification(RealAlgebraicError),
}

/// Typed result of a bounded zero-dimensional real solve.
#[derive(Clone, Debug)]
pub enum ZeroDimensionalSolveOutcome {
    /// A complete, exactly residual-verified real solution set.
    Complete(ZeroDimensionalSolutionSet),
    /// The ideal has positive dimension; no finite set is reported.
    PositiveDimensional,
    /// The system is zero-dimensional but outside the documented supported class.
    Unsupported(ZeroDimensionalUnsupported),
    /// A finite work bound stopped the solve; no partial set is reported.
    ResourceError(ZeroDimensionalResourceError),
}

/// Non-resource failures while validating or executing an exact backend.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum ZeroDimensionalSolverError {
    /// The triangular backend rejected malformed input or reported an invariant failure.
    #[error(transparent)]
    Triangular(#[from] RealPolynomialSolveError),
    /// The RUR backend reported a non-resource exact-algebra failure.
    #[error(transparent)]
    Rur(#[from] RurError),
    /// Exact arithmetic failed during independent residual verification.
    #[error(transparent)]
    RealAlgebraic(#[from] RealAlgebraicError),
    /// A returned point did not satisfy an exact solver invariant.
    #[error("zero-dimensional solver invariant failed: {0}")]
    InvariantViolation(&'static str),
}

/// Solves a bounded zero-dimensional real polynomial system over Q.
///
/// The supported class is the union of (1) zero-dimensional radical ideals
/// accepted by the exact RUR backend and (2) systems accepted by the triangular
/// backend in the natural or one of the bounded renamed variable orders. A
/// complete result includes an exact algebraic residual certificate for every
/// input equation at every point. Unsupported systems and resource exhaustion
/// never become an empty solution set.
pub fn solve_zero_dimensional_real_system(
    generators: &[Polynomial],
    variables: &[Symbol],
) -> Result<ZeroDimensionalSolveOutcome, ZeroDimensionalSolverError> {
    solve_zero_dimensional_real_system_with_limits(
        generators,
        variables,
        ZeroDimensionalSolverLimits::default(),
    )
}

/// Solves a system using caller-selected finite backend and ordering limits.
pub fn solve_zero_dimensional_real_system_with_limits(
    generators: &[Polynomial],
    variables: &[Symbol],
    limits: ZeroDimensionalSolverLimits,
) -> Result<ZeroDimensionalSolveOutcome, ZeroDimensionalSolverError> {
    match solve_real_polynomial_system_with_limits(generators, variables, limits.triangular) {
        Ok(result) => {
            return complete_outcome(
                generators,
                variables,
                result.solutions(),
                result.is_unit_ideal(),
                ZeroDimensionalSolverMethod::Triangular,
                limits.triangular.algebraic,
            );
        }
        Err(RealPolynomialSolveError::NonZeroDimensional) => {
            return Ok(ZeroDimensionalSolveOutcome::PositiveDimensional);
        }
        Err(RealPolynomialSolveError::UnsupportedAlgebraicExtension { .. }) => {}
        Err(error) if is_triangular_resource(&error) => {
            return Ok(ZeroDimensionalSolveOutcome::ResourceError(
                ZeroDimensionalResourceError::Triangular(error),
            ));
        }
        Err(error) => return Err(error.into()),
    }

    match solve_real_polynomial_system_rur_with_limits(generators, variables, limits.rur) {
        Ok(result) => {
            return complete_outcome(
                generators,
                variables,
                result.solutions(),
                result.is_unit_ideal(),
                ZeroDimensionalSolverMethod::RationalUnivariate,
                limits.rur.algebraic,
            );
        }
        Err(RurError::NonZeroDimensional) => {
            return Ok(ZeroDimensionalSolveOutcome::PositiveDimensional);
        }
        Err(RurError::NonRadicalIdeal { .. }) => {}
        Err(error) if is_rur_resource(&error) => {
            return Ok(ZeroDimensionalSolveOutcome::ResourceError(
                ZeroDimensionalResourceError::Rur(error),
            ));
        }
        Err(error) => return Err(error.into()),
    }

    let mut ordered_variables = variables.to_vec();
    ordered_variables.sort_unstable();
    let mut order = (0..ordered_variables.len()).collect::<Vec<_>>();
    let mut has_another_order = next_permutation(&mut order);
    let mut alternatives_tried = 0;

    while has_another_order && alternatives_tried < limits.max_alternative_variable_orderings {
        alternatives_tried += 1;
        let ordered = order
            .iter()
            .map(|index| ordered_variables[*index].clone())
            .collect::<Vec<_>>();
        let (renamed_generators, renamed_variables) =
            rename_system(generators, variables, &ordered)?;

        match solve_real_polynomial_system_with_limits(
            &renamed_generators,
            &renamed_variables,
            limits.triangular,
        ) {
            Ok(result) => {
                return complete_outcome(
                    generators,
                    variables,
                    result.solutions(),
                    result.is_unit_ideal(),
                    ZeroDimensionalSolverMethod::ReorderedTriangular {
                        orderings_tried: alternatives_tried + 1,
                    },
                    limits.triangular.algebraic,
                );
            }
            Err(RealPolynomialSolveError::NonZeroDimensional) => {
                return Ok(ZeroDimensionalSolveOutcome::PositiveDimensional);
            }
            Err(RealPolynomialSolveError::UnsupportedAlgebraicExtension { .. }) => {}
            Err(error) if is_triangular_resource(&error) => {
                return Ok(ZeroDimensionalSolveOutcome::ResourceError(
                    ZeroDimensionalResourceError::Triangular(error),
                ));
            }
            Err(error) => return Err(error.into()),
        }
        has_another_order = next_permutation(&mut order);
    }

    if has_another_order {
        return Ok(ZeroDimensionalSolveOutcome::ResourceError(
            ZeroDimensionalResourceError::VariableOrderings {
                limit: limits.max_alternative_variable_orderings,
            },
        ));
    }

    Ok(ZeroDimensionalSolveOutcome::Unsupported(
        ZeroDimensionalUnsupported::NoSupportedTriangularOrdering,
    ))
}

fn complete_outcome(
    generators: &[Polynomial],
    variables: &[Symbol],
    points: &[Vec<RealAlgebraic>],
    unit_ideal: bool,
    method: ZeroDimensionalSolverMethod,
    algebraic_limits: RealAlgebraicLimits,
) -> Result<ZeroDimensionalSolveOutcome, ZeroDimensionalSolverError> {
    match make_solution_set(
        generators,
        variables,
        points,
        unit_ideal,
        method,
        algebraic_limits,
    ) {
        Ok(solution_set) => Ok(ZeroDimensionalSolveOutcome::Complete(solution_set)),
        Err(ZeroDimensionalSolverError::RealAlgebraic(error)) if is_algebraic_resource(&error) => {
            Ok(ZeroDimensionalSolveOutcome::ResourceError(
                ZeroDimensionalResourceError::Certification(error),
            ))
        }
        Err(error) => Err(error),
    }
}

fn make_solution_set(
    generators: &[Polynomial],
    variables: &[Symbol],
    points: &[Vec<RealAlgebraic>],
    unit_ideal: bool,
    method: ZeroDimensionalSolverMethod,
    algebraic_limits: RealAlgebraicLimits,
) -> Result<ZeroDimensionalSolutionSet, ZeroDimensionalSolverError> {
    let mut solutions = Vec::with_capacity(points.len());
    for point in points {
        if point.len() != variables.len() {
            return Err(ZeroDimensionalSolverError::InvariantViolation(
                "backend returned a tuple with the wrong coordinate count",
            ));
        }
        for coordinate in point {
            coordinate.verify_certificate_with_limits(algebraic_limits)?;
        }
        let residuals = generators
            .iter()
            .enumerate()
            .map(|(equation_index, generator)| {
                let residual = evaluate_at(generator, variables, point, algebraic_limits)?;
                if !residual.is_zero() {
                    return Err(ZeroDimensionalSolverError::InvariantViolation(
                        "backend returned a point that fails an original generator",
                    ));
                }
                residual.verify_certificate_with_limits(algebraic_limits)?;
                Ok(EquationResidualCertificate {
                    equation_index,
                    residual,
                })
            })
            .collect::<Result<Vec<_>, ZeroDimensionalSolverError>>()?;
        let solution = VerifiedRealSolution {
            coordinates: point.clone(),
            residuals,
        };
        solution.verify_certificates_with_limits(algebraic_limits)?;
        solutions.push(solution);
    }

    Ok(ZeroDimensionalSolutionSet {
        variables: variables.to_vec(),
        solutions,
        unit_ideal,
        method,
    })
}

fn evaluate_at(
    polynomial: &Polynomial,
    variables: &[Symbol],
    point: &[RealAlgebraic],
    limits: RealAlgebraicLimits,
) -> Result<RealAlgebraic, ZeroDimensionalSolverError> {
    let mut sum = RealAlgebraic::from_rational_with_limits(BigRational::zero(), limits)?;
    for (exponents, coefficient) in polynomial.terms() {
        let mut term = RealAlgebraic::from_rational_with_limits(coefficient.clone(), limits)?;
        for (symbol, exponent) in polynomial.variables().iter().zip(exponents) {
            if *exponent == 0 {
                continue;
            }
            let index = variables
                .iter()
                .position(|variable| variable == symbol)
                .ok_or(ZeroDimensionalSolverError::InvariantViolation(
                    "an input generator uses an undeclared variable",
                ))?;
            let coordinate =
                point
                    .get(index)
                    .ok_or(ZeroDimensionalSolverError::InvariantViolation(
                        "a solution tuple is missing an input variable",
                    ))?;
            let power = algebraic_power(coordinate, *exponent, limits)?;
            term = term.multiply_with_limits(&power, limits)?;
        }
        sum = sum.add_with_limits(&term, limits)?;
    }
    Ok(sum)
}

fn algebraic_power(
    value: &RealAlgebraic,
    mut exponent: u32,
    limits: RealAlgebraicLimits,
) -> Result<RealAlgebraic, RealAlgebraicError> {
    if exponent == 1 {
        return Ok(value.clone());
    }
    let mut result: Option<RealAlgebraic> = None;
    let mut factor = value.clone();
    while exponent > 0 {
        if exponent & 1 == 1 {
            result = Some(match result {
                Some(previous) => previous.multiply_with_limits(&factor, limits)?,
                None => factor.clone(),
            });
        }
        exponent >>= 1;
        if exponent > 0 {
            factor = factor.multiply_with_limits(&factor, limits)?;
        }
    }
    result.ok_or(RealAlgebraicError::InvariantViolation(
        "positive polynomial exponent produced no algebraic power",
    ))
}

fn rename_system(
    generators: &[Polynomial],
    variables: &[Symbol],
    order: &[Symbol],
) -> Result<(Vec<Polynomial>, Vec<Symbol>), ZeroDimensionalSolverError> {
    let mapping = order
        .iter()
        .enumerate()
        .map(|(rank, variable)| {
            (
                variable.clone(),
                Symbol::new(format!("__a13_order_{rank:08}")),
            )
        })
        .collect::<BTreeMap<_, _>>();
    let renamed_generators = generators
        .iter()
        .map(|polynomial| rename_polynomial(polynomial, &mapping))
        .collect::<Result<Vec<_>, _>>()?;
    let renamed_variables = variables
        .iter()
        .map(|variable| {
            mapping
                .get(variable)
                .cloned()
                .ok_or(ZeroDimensionalSolverError::InvariantViolation(
                    "a declared variable disappeared during order renaming",
                ))
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok((renamed_generators, renamed_variables))
}

fn rename_polynomial(
    polynomial: &Polynomial,
    mapping: &BTreeMap<Symbol, Symbol>,
) -> Result<Polynomial, ZeroDimensionalSolverError> {
    let mut renamed_variables = polynomial
        .variables()
        .iter()
        .map(|variable| {
            mapping
                .get(variable)
                .cloned()
                .ok_or(ZeroDimensionalSolverError::InvariantViolation(
                    "a generator variable disappeared during order renaming",
                ))
        })
        .collect::<Result<Vec<_>, _>>()?;
    renamed_variables.sort_unstable();
    let mut terms = BTreeMap::new();
    for (exponents, coefficient) in polynomial.terms() {
        let mut renamed_exponents = vec![0; renamed_variables.len()];
        for (old_index, variable) in polynomial.variables().iter().enumerate() {
            let renamed =
                mapping
                    .get(variable)
                    .ok_or(ZeroDimensionalSolverError::InvariantViolation(
                        "a generator variable disappeared during order renaming",
                    ))?;
            let new_index = renamed_variables.binary_search(renamed).map_err(|_| {
                ZeroDimensionalSolverError::InvariantViolation(
                    "a renamed variable is absent from its polynomial",
                )
            })?;
            renamed_exponents[new_index] = exponents[old_index];
        }
        terms.insert(
            Monomial(renamed_exponents.into_boxed_slice()),
            coefficient.clone(),
        );
    }
    Ok(Polynomial {
        variables: renamed_variables,
        terms,
    })
}

fn next_permutation(values: &mut [usize]) -> bool {
    let Some(pivot) = (0..values.len().saturating_sub(1))
        .rev()
        .find(|index| values[*index] < values[*index + 1])
    else {
        return false;
    };
    let successor = (pivot + 1..values.len())
        .rev()
        .find(|index| values[*index] > values[pivot])
        .expect("a permutation pivot has a successor");
    values.swap(pivot, successor);
    values[pivot + 1..].reverse();
    true
}

fn is_triangular_resource(error: &RealPolynomialSolveError) -> bool {
    matches!(
        error,
        RealPolynomialSolveError::ResourceLimit { .. }
            | RealPolynomialSolveError::Groebner(GroebnerBasisError::ResourceLimit { .. })
            | RealPolynomialSolveError::RealAlgebraic(RealAlgebraicError::ResourceLimit { .. })
            | RealPolynomialSolveError::RealAlgebraic(RealAlgebraicError::Groebner(
                GroebnerBasisError::ResourceLimit { .. }
            ))
    )
}

fn is_rur_resource(error: &RurError) -> bool {
    matches!(
        error,
        RurError::ResourceLimit { .. }
            | RurError::Groebner(GroebnerBasisError::ResourceLimit { .. })
            | RurError::RealAlgebraic(RealAlgebraicError::ResourceLimit { .. })
            | RurError::RealAlgebraic(RealAlgebraicError::Groebner(
                GroebnerBasisError::ResourceLimit { .. }
            ))
    )
}

fn is_algebraic_resource(error: &RealAlgebraicError) -> bool {
    matches!(
        error,
        RealAlgebraicError::ResourceLimit { .. }
            | RealAlgebraicError::Groebner(GroebnerBasisError::ResourceLimit { .. })
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Expr;
    use crate::math::{solve_real_polynomial_system, solve_real_polynomial_system_rur};

    fn polynomial(expression: Expr) -> Polynomial {
        Polynomial::from_expr(&expression).expect("test expression is a polynomial")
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

    #[test]
    fn reordered_triangular_backend_adds_nonradical_coverage_with_residuals() {
        let x_squared_minus_y =
            polynomial(sum([pow("x", 2), Expr::mul([Expr::integer(-1), var("y")])]));
        let y_squared_minus_two = sum([pow("y", 2), Expr::integer(-2)]);
        let repeated_y_eliminant =
            polynomial(Expr::pow(y_squared_minus_two, 2).expect("nonnegative exponent"));
        let generators = [x_squared_minus_y, repeated_y_eliminant];
        let variables = [Symbol::new("x"), Symbol::new("y")];

        assert!(matches!(
            solve_real_polynomial_system(&generators, &variables),
            Err(RealPolynomialSolveError::UnsupportedAlgebraicExtension { .. })
        ));
        assert!(matches!(
            solve_real_polynomial_system_rur(&generators, &variables),
            Err(RurError::NonRadicalIdeal { .. })
        ));

        let ZeroDimensionalSolveOutcome::Complete(solutions) =
            solve_zero_dimensional_real_system(&generators, &variables).unwrap()
        else {
            panic!("reordered triangular solving should be complete");
        };
        assert_eq!(solutions.solutions().len(), 2);
        assert_eq!(
            solutions.method(),
            ZeroDimensionalSolverMethod::ReorderedTriangular { orderings_tried: 2 }
        );
        for solution in solutions.solutions() {
            assert_eq!(solution.coordinates().len(), 2);
            assert_eq!(solution.residual_certificates().len(), generators.len());
            assert!(solution.equations_are_verified());
            for (index, certificate) in solution.residual_certificates().iter().enumerate() {
                assert_eq!(certificate.equation_index(), index);
                assert!(certificate.residual().is_zero());
            }
            solution
                .verify_certificates_with_limits(RealAlgebraicLimits::default())
                .unwrap();
        }
    }

    #[test]
    fn nonradical_degenerate_systems_and_contradictions_are_complete() {
        let x_squared = polynomial(pow("x", 2));
        assert!(
            solve_real_polynomial_system(std::slice::from_ref(&x_squared), &[Symbol::new("x")])
                .is_ok()
        );
        assert!(matches!(
            solve_real_polynomial_system_rur(std::slice::from_ref(&x_squared), &[Symbol::new("x")]),
            Err(RurError::NonRadicalIdeal { .. })
        ));
        let x_value = solve_zero_dimensional_real_system(
            std::slice::from_ref(&x_squared),
            &[Symbol::new("x")],
        )
        .unwrap();
        let ZeroDimensionalSolveOutcome::Complete(x_value) = x_value else {
            panic!("x^2 = 0 is a finite real system");
        };
        assert_eq!(x_value.solutions().len(), 1);
        assert!(!x_value.is_unit_ideal());
        assert!(x_value.solutions()[0].equations_are_verified());

        let y_squared = polynomial(pow("y", 2));
        assert!(
            solve_real_polynomial_system(
                &[x_squared.clone(), y_squared.clone()],
                &[Symbol::new("x"), Symbol::new("y")]
            )
            .is_ok()
        );
        assert!(matches!(
            solve_real_polynomial_system_rur(
                &[x_squared.clone(), y_squared.clone()],
                &[Symbol::new("x"), Symbol::new("y")]
            ),
            Err(RurError::NonRadicalIdeal { .. })
        ));
        let pair = solve_zero_dimensional_real_system(
            &[x_squared, y_squared],
            &[Symbol::new("x"), Symbol::new("y")],
        )
        .unwrap();
        let ZeroDimensionalSolveOutcome::Complete(pair) = pair else {
            panic!("x^2 = y^2 = 0 is a finite real system");
        };
        assert_eq!(pair.solutions().len(), 1);
        assert!(pair.solutions()[0].equations_are_verified());

        let x = var("x");
        let x_minus_one = polynomial(sum([x.clone(), Expr::integer(-1)]));
        let contradiction =
            solve_zero_dimensional_real_system(&[polynomial(x), x_minus_one], &[Symbol::new("x")])
                .unwrap();
        let ZeroDimensionalSolveOutcome::Complete(contradiction) = contradiction else {
            panic!("contradictory equations should be a complete empty set");
        };
        assert!(contradiction.solutions().is_empty());
        assert!(contradiction.is_unit_ideal());
    }

    #[test]
    fn distinguishes_no_real_points_positive_dimension_and_unsupported() {
        let no_real_roots = polynomial(sum([pow("x", 2), Expr::integer(1)]));
        let no_real =
            solve_zero_dimensional_real_system(&[no_real_roots], &[Symbol::new("x")]).unwrap();
        let ZeroDimensionalSolveOutcome::Complete(no_real) = no_real else {
            panic!("a proper zero-dimensional ideal with no real roots is complete");
        };
        assert!(no_real.solutions().is_empty());
        assert!(!no_real.is_unit_ideal());

        let line = polynomial(sum([var("x"), Expr::mul([Expr::integer(-1), var("y")])]));
        assert!(matches!(
            solve_zero_dimensional_real_system(&[line], &[Symbol::new("x"), Symbol::new("y")])
                .unwrap(),
            ZeroDimensionalSolveOutcome::PositiveDimensional
        ));

        let x_squared_plus_y_squared_minus_two =
            polynomial(sum([pow("x", 2), pow("y", 2), Expr::integer(-2)]));
        let difference_of_squares = sum([pow("x", 2), Expr::mul([Expr::integer(-1), pow("y", 2)])]);
        let repeated_difference =
            polynomial(Expr::pow(difference_of_squares, 2).expect("nonnegative exponent"));
        assert!(matches!(
            solve_zero_dimensional_real_system(
                &[x_squared_plus_y_squared_minus_two, repeated_difference],
                &[Symbol::new("x"), Symbol::new("y")],
            )
            .unwrap(),
            ZeroDimensionalSolveOutcome::Unsupported(
                ZeroDimensionalUnsupported::NoSupportedTriangularOrdering
            )
        ));
    }

    #[test]
    fn ordering_bound_is_resource_error_not_unsupported_or_empty() {
        let x_squared_minus_y =
            polynomial(sum([pow("x", 2), Expr::mul([Expr::integer(-1), var("y")])]));
        let y_squared_minus_two = sum([pow("y", 2), Expr::integer(-2)]);
        let repeated_y_eliminant =
            polynomial(Expr::pow(y_squared_minus_two, 2).expect("nonnegative exponent"));
        let outcome = solve_zero_dimensional_real_system_with_limits(
            &[x_squared_minus_y, repeated_y_eliminant],
            &[Symbol::new("x"), Symbol::new("y")],
            ZeroDimensionalSolverLimits {
                max_alternative_variable_orderings: 0,
                ..ZeroDimensionalSolverLimits::default()
            },
        )
        .unwrap();
        assert!(matches!(
            outcome,
            ZeroDimensionalSolveOutcome::ResourceError(
                ZeroDimensionalResourceError::VariableOrderings { limit: 0 }
            )
        ));
    }
}
