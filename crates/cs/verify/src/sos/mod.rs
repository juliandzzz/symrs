//! Exact rational SOS, semialgebraic positivity, and polynomial Lyapunov certificates.
//!
//! Numerical semidefinite feasibility proposes Gram matrices; only exact weighted
//! sums and polynomial identities can certify a result.

mod basis;
mod gram;
mod sdp;

use std::collections::BTreeSet;

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs::math::solving::linear_program::LinearProgramError;
use symrs::math::solving::real_geometry::GeometryError;
use symrs::{Polynomial, Symbol};
use symrs_algebra::PolynomialError;
use thiserror::Error;

use crate::polynomial::{ExpansionError, PolynomialLimits, Work};

use self::basis::{
    Terms, add_powers, bounded, degree, newton, polynomial_from_terms, rational, terms_in,
};
use self::gram::Problem;

/// Bounds the dense search. Exact validation and expansion have separate fixed work limits.
#[derive(Clone, Copy, Debug)]
pub struct SosOptions {
    max_columns: usize,
    max_iterations: usize,
    max_denominator: u32,
}

impl SosOptions {
    /// Constructs search options. The limits must be positive; at most 512 affine
    /// columns and 1,000 SDP iterations are supported.
    /// The denominator bound applies to rounding free Gram coordinates, not
    /// to the coefficients of the reconstructed certificate.
    pub const fn new(max_columns: usize, max_iterations: usize, max_denominator: u32) -> Self {
        Self {
            max_columns,
            max_iterations,
            max_denominator,
        }
    }
}

impl Default for SosOptions {
    fn default() -> Self {
        Self::new(128, 80, 65_536)
    }
}

/// Invalid inputs or resource limits encountered by certificate search or verification.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum SosError {
    #[error("invalid SOS options: {0}")]
    Options(&'static str),
    #[error("invalid SOS input: {0}")]
    Input(&'static str),
    #[error("degree bound exceeds the supported degree of 128")]
    DegreeLimit,
    #[error("affine Gram problem exceeded the column limit ({0})")]
    ColumnLimit(usize),
    #[error("Gram coefficients exceed the floating-point dynamic range")]
    NumericalRange,
    #[error(transparent)]
    Expansion(#[from] ExpansionError),
    #[error(transparent)]
    Polynomial(#[from] PolynomialError),
    #[error(transparent)]
    NewtonPolytope(LinearProgramError),
    #[error(transparent)]
    Gram(GeometryError),
}

/// An exact identity `p = sum_i weight_i * square_i^2` with positive rational weights.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SosCertificate {
    squares: Vec<(BigRational, Polynomial)>,
    basis_size: usize,
}

impl SosCertificate {
    pub fn weighted_squares(&self) -> &[(BigRational, Polynomial)] {
        &self.squares
    }

    /// Number of monomials used in the Gram block before factorization.
    pub fn basis_size(&self) -> usize {
        self.basis_size
    }

    /// Checks the weighted-square identity exactly.
    pub fn verify(&self, polynomial: &Polynomial) -> Result<bool, SosError> {
        let mut work = new_work();
        validate_polynomial(polynomial, &mut work)?;
        let expanded = self.expand(&mut work)?;
        same_polynomial(polynomial, &expanded, &mut work)
    }

    fn expand(&self, work: &mut Work) -> Result<Polynomial, SosError> {
        let mut result = Polynomial::zero();
        for (weight, square) in &self.squares {
            assert!(weight.is_positive());
            let term = product(square, square, work)?;
            let weighted = work.scale(&term, weight.clone())?;
            result = work.add(&result, &weighted)?;
        }
        Ok(result)
    }
}

/// A bounded-degree identity `p = sigma0 + sum_j sigma_j*g_j + sum_k lambda_k*h_k`.
/// It proves `p >= 0` wherever all `g_j >= 0` and all `h_k = 0`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PutinarCertificate {
    max_degree: u32,
    sigma0: SosCertificate,
    inequalities: Vec<SosCertificate>,
    equalities: Vec<Polynomial>,
}

impl PutinarCertificate {
    pub fn sigma0(&self) -> &SosCertificate {
        &self.sigma0
    }

    /// SOS multipliers in the input inequality order.
    pub fn inequality_multipliers(&self) -> &[SosCertificate] {
        &self.inequalities
    }

    /// Unrestricted rational polynomial multipliers in the input equality order.
    pub fn equality_multipliers(&self) -> &[Polynomial] {
        &self.equalities
    }

    pub fn degree_bound(&self) -> u32 {
        self.max_degree
    }

    /// Checks the identity and degree bound for the supplied ordered constraints.
    pub fn verify(
        &self,
        polynomial: &Polynomial,
        inequalities: &[Polynomial],
        equalities: &[Polynomial],
    ) -> Result<bool, SosError> {
        self.verify_with_work(polynomial, inequalities, equalities, &mut new_work())
    }

    fn verify_with_work(
        &self,
        polynomial: &Polynomial,
        inequalities: &[Polynomial],
        equalities: &[Polynomial],
        work: &mut Work,
    ) -> Result<bool, SosError> {
        if self.inequalities.len() != inequalities.len()
            || self.equalities.len() != equalities.len()
        {
            return Ok(false);
        }
        validate_polynomial(polynomial, work)?;
        let mut sum = self.sigma0.expand(work)?;
        if polynomial_degree(&sum) > self.max_degree {
            return Ok(false);
        }
        for (sigma, g) in self.inequalities.iter().zip(inequalities) {
            validate_polynomial(g, work)?;
            let multiplier = sigma.expand(work)?;
            let term = product(&multiplier, g, work)?;
            if polynomial_degree(&term) > self.max_degree {
                return Ok(false);
            }
            sum = work.add(&sum, &term)?;
        }
        for (lambda, h) in self.equalities.iter().zip(equalities) {
            validate_polynomial(h, work)?;
            let term = product(lambda, h, work)?;
            if polynomial_degree(&term) > self.max_degree {
                return Ok(false);
            }
            sum = work.add(&sum, &term)?;
        }
        same_polynomial(polynomial, &sum, work)
    }
}

/// An exact Lyapunov function with `V(0) = 0`, `V >= epsilon * ||x||²`, and
/// `grad(V) * f <= 0`. The derivative condition is non-strict.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LyapunovCertificate {
    function: Polynomial,
    value_sos: SosCertificate,
    decrease_sos: SosCertificate,
}

impl LyapunovCertificate {
    pub fn function(&self) -> &Polynomial {
        &self.function
    }

    /// SOS certificate for `V - epsilon * ||x||²`.
    pub fn value_sos(&self) -> &SosCertificate {
        &self.value_sos
    }

    /// SOS certificate for `-grad(V) * f`.
    pub fn decrease_sos(&self) -> &SosCertificate {
        &self.decrease_sos
    }

    /// Checks both identities and the origin equilibrium over the rational ring.
    pub fn verify(
        &self,
        variables: &[Symbol],
        dynamics: &[Polynomial],
        epsilon: &BigRational,
    ) -> Result<bool, SosError> {
        let mut work = new_work();
        let dynamics = validate_dynamics(variables, dynamics, epsilon, &mut work)?;
        if self
            .function
            .variables()
            .iter()
            .any(|v| !variables.contains(v))
        {
            return Ok(false);
        }
        self.verify_with_work(variables, &dynamics, epsilon, &mut work)
    }

    fn verify_with_work(
        &self,
        variables: &[Symbol],
        dynamics: &[Terms],
        epsilon: &BigRational,
        work: &mut Work,
    ) -> Result<bool, SosError> {
        let value = terms_in(&self.function, variables);
        if value.contains_key(&vec![0; variables.len()]) {
            return Ok(false);
        }
        let margin = polynomial_from_terms(variables, norm_terms(variables.len(), epsilon));
        let value_sos = self.value_sos.expand(work)?;
        let expanded_value = work.add(&margin, &value_sos)?;
        let derivative = polynomial_from_terms(variables, negative_lie(&value, dynamics, work)?);
        let expanded_decrease = self.decrease_sos.expand(work)?;
        Ok(same_polynomial(&self.function, &expanded_value, work)?
            && same_polynomial(&derivative, &expanded_decrease, work)?)
    }
}

/// Searches for an exact SOS witness after Newton-polytope basis reduction.
/// `Ok(None)` means no certificate was found, not a proof of non-SOS.
pub fn decompose_sos(
    polynomial: &Polynomial,
    options: SosOptions,
) -> Result<Option<SosCertificate>, SosError> {
    validate_options(options)?;
    let mut work = new_work();
    validate_polynomial(polynomial, &mut work)?;
    let variables = polynomial.variables();
    validate_variables(variables)?;
    let target = terms_in(polynomial, variables);
    if !degree(&target).is_multiple_of(2) {
        return Ok(None);
    }
    let basis = newton(&target, options.max_columns, &mut work)?;
    let mut problem = Problem::new(variables, target, options);
    problem.add_gram(
        basis,
        |p, _| Ok(Terms::from([(p.to_vec(), BigRational::one())])),
        &mut work,
    )?;
    let Some(solution) = problem.solve(&mut work)? else {
        return Ok(None);
    };
    let (grams, free) = solution.into_parts();
    assert!(free.is_empty());
    let [certificate] = exact_array(grams);
    let expanded = certificate.expand(&mut work)?;
    assert!(
        same_polynomial(polynomial, &expanded, &mut work)?,
        "SOS affine matching produced a different polynomial"
    );
    Ok(Some(certificate))
}

/// Searches for an exact Putinar identity in which every summand has total
/// degree at most `max_degree`. `Ok(None)` does not disprove positivity.
pub fn putinar_certificate(
    polynomial: &Polynomial,
    inequalities: &[Polynomial],
    equalities: &[Polynomial],
    max_degree: u32,
    options: SosOptions,
) -> Result<Option<PutinarCertificate>, SosError> {
    validate_options(options)?;
    validate_degree(max_degree)?;
    let mut work = new_work();
    let mut variables = BTreeSet::new();
    for p in std::iter::once(polynomial)
        .chain(inequalities)
        .chain(equalities)
    {
        validate_polynomial(p, &mut work)?;
        variables.extend(p.variables().iter().cloned());
    }
    let variables: Vec<_> = variables.into_iter().collect();
    validate_variables(&variables)?;
    let target = terms_in(polynomial, &variables);
    if degree(&target) > max_degree {
        return Ok(None);
    }
    let mut problem = Problem::new(&variables, target, options);
    // Pivot unrestricted multipliers first so the remaining Gram directions
    // are independent after projecting out purely free multiplier directions.
    for h in equalities {
        let factor = terms_in(h, &variables);
        let basis = multiplier_basis(&factor, variables.len(), max_degree, 1, options, &mut work)?;
        problem.add_free(basis, &factor, &mut work)?;
    }
    let basis = bounded(
        variables.len(),
        0,
        max_degree / 2,
        options.max_columns,
        &mut work,
    )?;
    let unit = Terms::from([(vec![0; variables.len()], BigRational::one())]);
    problem.add_weighted_gram(basis, &unit, &mut work)?;
    for g in inequalities {
        let factor = terms_in(g, &variables);
        let basis = multiplier_basis(&factor, variables.len(), max_degree, 2, options, &mut work)?;
        problem.add_weighted_gram(basis, &factor, &mut work)?;
    }
    let Some(solution) = problem.solve(&mut work)? else {
        return Ok(None);
    };
    let (grams, equalities_multipliers) = solution.into_parts();
    let mut grams = grams.into_iter();
    let certificate = PutinarCertificate {
        max_degree,
        sigma0: grams.next().expect("Putinar constant Gram block"),
        inequalities: grams.collect(),
        equalities: equalities_multipliers,
    };
    assert!(
        certificate.verify_with_work(polynomial, inequalities, equalities, &mut work)?,
        "Putinar affine matching produced a different polynomial"
    );
    Ok(Some(certificate))
}

/// Searches all SOS Gram blocks for `V - epsilon * ||x||²` and `-grad(V) * f`
/// with `V` of total degree at most `degree_bound`. Input dynamics are ordered
/// as `variables` and must vanish at the origin. `Ok(None)` is inconclusive.
pub fn synthesize_lyapunov(
    variables: &[Symbol],
    dynamics: &[Polynomial],
    degree_bound: u32,
    epsilon: &BigRational,
    options: SosOptions,
) -> Result<Option<LyapunovCertificate>, SosError> {
    validate_options(options)?;
    validate_degree(degree_bound)?;
    if degree_bound < 2 {
        return Err(SosError::Input("Lyapunov degree must be at least two"));
    }
    let mut work = new_work();
    let dynamics = validate_dynamics(variables, dynamics, epsilon, &mut work)?;
    let margin = norm_terms(variables.len(), epsilon);
    let bound = 2 * (degree_bound / 2);
    let dynamics_degree = dynamics
        .iter()
        .map(degree)
        .max()
        .expect("one dynamic per state");
    let mut problem = Problem::new(
        variables,
        negative_lie(&margin, &dynamics, &mut work)?,
        options,
    );
    let value_basis = bounded(
        variables.len(),
        1,
        bound / 2,
        options.max_columns,
        &mut work,
    )?;
    // Retain every possible degree here: separate Gram terms can cancel in the Lie derivative.
    let derivative_bound = bound + dynamics_degree.saturating_sub(1);
    validate_degree(derivative_bound)?;
    let decrease_basis = bounded(
        variables.len(),
        1,
        derivative_bound / 2,
        options.max_columns,
        &mut work,
    )?;
    problem.add_gram(
        value_basis,
        |p, work| {
            let mut column = negative_lie_monomial(p, &dynamics, work)?;
            column.values_mut().for_each(|c| *c = -&*c);
            Ok(column)
        },
        &mut work,
    )?;
    problem.add_gram(
        decrease_basis,
        |p, _| Ok(Terms::from([(p.to_vec(), BigRational::one())])),
        &mut work,
    )?;
    let Some(solution) = problem.solve(&mut work)? else {
        return Ok(None);
    };
    let (grams, free) = solution.into_parts();
    assert!(free.is_empty());
    let [value_sos, decrease_sos] = exact_array(grams);
    let margin = polynomial_from_terms(variables, margin);
    let value = value_sos.expand(&mut work)?;
    let function = work.add(&margin, &value)?;
    let certificate = LyapunovCertificate {
        function,
        value_sos,
        decrease_sos,
    };
    assert!(polynomial_degree(&certificate.function) <= degree_bound);
    assert!(
        certificate.verify_with_work(variables, &dynamics, epsilon, &mut work)?,
        "Lyapunov affine matching produced different identities"
    );
    Ok(Some(certificate))
}

fn validate_options(options: SosOptions) -> Result<(), SosError> {
    if !(1..=512).contains(&options.max_columns) {
        return Err(SosError::Options("max_columns must be in 1..=512"));
    }
    if !(1..=1_000).contains(&options.max_iterations) {
        return Err(SosError::Options("max_iterations must be in 1..=1000"));
    }
    if options.max_denominator == 0 {
        return Err(SosError::Options("max_denominator must be positive"));
    }
    Ok(())
}

fn validate_variables(variables: &[Symbol]) -> Result<(), SosError> {
    if variables.len() > 12 {
        return Err(SosError::Input("at most twelve variables are supported"));
    }
    if variables.iter().collect::<BTreeSet<_>>().len() != variables.len() {
        return Err(SosError::Input("variables must be distinct"));
    }
    Ok(())
}

fn validate_degree(degree: u32) -> Result<(), SosError> {
    if degree > 128 {
        return Err(SosError::DegreeLimit);
    }
    Ok(())
}

fn validate_polynomial(polynomial: &Polynomial, work: &mut Work) -> Result<(), SosError> {
    work.validate(polynomial)?;
    if polynomial.terms().any(|(_, c)| !c.denom().is_positive()) {
        return Err(SosError::Input("rational denominators must be positive"));
    }
    Ok(())
}

fn validate_dynamics(
    variables: &[Symbol],
    dynamics: &[Polynomial],
    epsilon: &BigRational,
    work: &mut Work,
) -> Result<Vec<Terms>, SosError> {
    validate_variables(variables)?;
    if variables.is_empty() || variables.len() != dynamics.len() {
        return Err(SosError::Input(
            "one dynamic per nonempty state list is required",
        ));
    }
    if !epsilon.denom().is_positive() || !epsilon.is_positive() {
        return Err(SosError::Input("epsilon must be a positive rational"));
    }
    if epsilon.numer().bits().max(epsilon.denom().bits()) > 4096 {
        use crate::polynomial::PolynomialResource;
        return Err(ExpansionError::Limit(PolynomialResource::CoefficientBits).into());
    }
    dynamics
        .iter()
        .map(|p| {
            validate_polynomial(p, work)?;
            if p.variables().iter().any(|v| !variables.contains(v)) {
                return Err(SosError::Input(
                    "dynamics depend on symbols outside the state list",
                ));
            }
            let terms = terms_in(p, variables);
            if terms.contains_key(&vec![0; variables.len()]) {
                return Err(SosError::Input("the origin must be an equilibrium"));
            }
            Ok(terms)
        })
        .collect()
}

fn multiplier_basis(
    factor: &Terms,
    arity: usize,
    bound: u32,
    divisor: u32,
    options: SosOptions,
    work: &mut Work,
) -> Result<Vec<Vec<u32>>, SosError> {
    if factor.is_empty() {
        return Ok(Vec::new());
    }
    let Some(remaining) = bound.checked_sub(degree(factor)) else {
        return Ok(Vec::new());
    };
    bounded(arity, 0, remaining / divisor, options.max_columns, work)
}

fn negative_lie(value: &Terms, dynamics: &[Terms], work: &mut Work) -> Result<Terms, SosError> {
    let mut result: Terms = Terms::new();
    for (powers, coefficient) in value {
        for (powers, entry) in negative_lie_monomial(powers, dynamics, work)? {
            *result.entry(powers).or_default() += coefficient * entry;
        }
    }
    result.retain(|_, c| !c.is_zero());
    Ok(result)
}

fn negative_lie_monomial(
    powers: &[u32],
    dynamics: &[Terms],
    work: &mut Work,
) -> Result<Terms, SosError> {
    assert_eq!(powers.len(), dynamics.len());
    let mut image: Terms = Terms::new();
    for (i, (&power, dynamic)) in powers.iter().zip(dynamics).enumerate() {
        if power == 0 {
            continue;
        }
        work.charge(dynamic.len().max(1))?;
        let multiplier = rational(power);
        let mut partial = powers.to_vec();
        partial[i] -= 1;
        for (term, coefficient) in dynamic {
            *image.entry(add_powers(&partial, term)).or_default() -= &multiplier * coefficient;
        }
    }
    image.retain(|_, c| !c.is_zero());
    Ok(image)
}

fn norm_terms(arity: usize, epsilon: &BigRational) -> Terms {
    (0..arity)
        .map(|i| {
            let mut powers = vec![0; arity];
            powers[i] = 2;
            (
                powers,
                BigRational::new(epsilon.numer().clone(), epsilon.denom().clone()),
            )
        })
        .collect()
}

fn polynomial_degree(p: &Polynomial) -> u32 {
    p.terms()
        .map(|(powers, _)| powers.iter().sum())
        .max()
        .unwrap_or(0)
}

fn product(a: &Polynomial, b: &Polynomial, work: &mut Work) -> Result<Polynomial, SosError> {
    work.charge(a.term_count().saturating_mul(b.term_count()).max(1))?;
    let product = a.mul(b)?;
    work.validate(&product)?;
    Ok(product)
}

fn same_polynomial(a: &Polynomial, b: &Polynomial, work: &mut Work) -> Result<bool, SosError> {
    Ok(work.sub(a, b)?.is_zero())
}

fn exact_array<T, const N: usize>(items: Vec<T>) -> [T; N] {
    items
        .try_into()
        .unwrap_or_else(|_| panic!("expected {N} Gram blocks"))
}

fn new_work() -> Work {
    Work::new(PolynomialLimits::default())
}

#[cfg(test)]
mod tests {
    use symrs_algebra::PolynomialError;

    use super::*;

    fn polynomial(source: &str) -> Polynomial {
        Polynomial::from_expr(&symrs::parse_expr(source).expect("test expression parses"))
            .unwrap_or_else(|e: PolynomialError| panic!("test expression is polynomial: {e}"))
    }

    #[test]
    fn decomposes_a_bivariate_quartic_with_nontrivial_gram_freedom() {
        let p = polynomial("x^4 + 6*x^2*y^2 + y^4");
        let cert = decompose_sos(&p, SosOptions::default())
            .unwrap()
            .expect("exact SOS");
        assert_eq!(cert.basis_size(), 3);
        assert!(cert.verify(&p).unwrap());
        assert!(!cert.verify(&polynomial("x^4 + 5*x^2*y^2 + y^4")).unwrap());
        assert!(cert.weighted_squares().iter().all(|(w, _)| w.is_positive()));
    }

    #[test]
    fn rounds_a_singular_quartic_to_an_exact_certificate() {
        let p = polynomial("(2/3)*(x^2 + x*y - y^2)^2");
        let cert = decompose_sos(&p, SosOptions::default())
            .unwrap()
            .expect("exact singular SOS");
        assert_eq!(cert.weighted_squares().len(), 1);
        assert_eq!(
            cert.weighted_squares()[0].0,
            BigRational::new(2.into(), 3.into())
        );
        assert!(cert.verify(&p).unwrap());
    }

    #[test]
    fn uses_the_full_newton_hull_not_just_coordinate_and_degree_bounds() {
        let p = polynomial("1 + x^4*y^2");
        let cert = decompose_sos(&p, SosOptions::new(3, 80, 65_536))
            .unwrap()
            .expect("two-monomial Newton basis");
        assert_eq!(cert.basis_size(), 2);
        assert!(cert.verify(&p).unwrap());
    }

    #[test]
    fn certifies_a_unit_disk_identity_using_both_multiplier_types() {
        let p = polynomial("1 - x^2 - y^2 + x*y");
        let g = [polynomial("1 - x^2 - y^2")];
        let h = [polynomial("y")];
        let cert = putinar_certificate(&p, &g, &h, 2, SosOptions::default())
            .unwrap()
            .expect("disk identity");
        assert_eq!(cert.degree_bound(), 2);
        assert!(
            !cert.inequality_multipliers()[0]
                .weighted_squares()
                .is_empty()
        );
        assert!(!cert.equality_multipliers()[0].is_zero());
        assert!(cert.verify(&p, &g, &h).unwrap());
        assert!(!cert.verify(&p, &g, &[]).unwrap());
        assert!(
            putinar_certificate(&p, &g, &h, 1, SosOptions::default())
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn synthesizes_a_lyapunov_certificate_for_nonlinear_dynamics() {
        let variables = [Symbol::new("y"), Symbol::new("x")];
        let dynamics = [polynomial("-y - x*y"), polynomial("-x + y^2")];
        let epsilon = BigRational::new(1.into(), 2.into());
        let cert = synthesize_lyapunov(&variables, &dynamics, 2, &epsilon, SosOptions::default())
            .unwrap()
            .expect("global Lyapunov certificate");
        assert_eq!(polynomial_degree(cert.function()), 2);
        assert!(cert.verify(&variables, &dynamics, &epsilon).unwrap());
        let unstable = [polynomial("y"), polynomial("x")];
        assert!(!cert.verify(&variables, &unstable, &epsilon).unwrap());
    }

    #[test]
    fn distinguishes_invalid_input_from_an_uncertified_polynomial() {
        let options = SosOptions::default();
        assert!(
            decompose_sos(&polynomial("-x^2"), options)
                .unwrap()
                .is_none()
        );
        assert!(
            decompose_sos(&polynomial("x^3"), options)
                .unwrap()
                .is_none()
        );
        let zero = Polynomial::zero();
        let cert = decompose_sos(&zero, options).unwrap().unwrap();
        assert!(cert.weighted_squares().is_empty());
        assert!(cert.verify(&zero).unwrap());
        assert!(matches!(
            decompose_sos(&zero, SosOptions::new(0, 80, 1)),
            Err(SosError::Options(_))
        ));
        assert!(matches!(
            synthesize_lyapunov(
                &[Symbol::new("x")],
                &[polynomial("1 - x")],
                2,
                &BigRational::one(),
                options
            ),
            Err(SosError::Input(_)),
        ));
    }
}
