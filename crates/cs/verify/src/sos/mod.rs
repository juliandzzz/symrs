//! Exact rational SOS, semialgebraic positivity, and polynomial Lyapunov certificates.
//!
//! Numerical semidefinite feasibility proposes Gram matrices; only exact weighted
//! sums and polynomial identities can certify a result.

mod affine;
mod basis;
mod binomial;
mod completion;
pub mod external_sdp;
mod gram;
pub mod matrix;
mod putinar;
mod quadratic;
pub mod rounding;
mod sdp;
mod sparsity;

pub use symrs::math::real_geometry::sos::FactoredSos as SosCertificate;

pub use self::external_sdp::decompose_sos_with_oracle;
pub use self::putinar::{PutinarCertificate, putinar_certificate, putinar_matrix_certificate};
pub use self::sparsity::SosSparsity;

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs::math::solving::linear_program::LinearProgramError;
use symrs::math::solving::real_geometry::{CadLimits, GeometryError, sos as exact};
use symrs::{Polynomial, Symbol};
use symrs_algebra::PolynomialError;
use thiserror::Error;

use crate::polynomial::{ExpansionError, PolynomialLimits, Work};

use self::basis::{
    Terms, add_powers, bounded, degree, newton, polynomial_degree, polynomial_from_terms, rational,
    terms_in, validate_polynomial, validate_variables,
};
use self::gram::Problem;
use self::sparsity::Multiplier;

/// Limits per relaxation. Sparse and dense fallback attempts have independent work budgets.
#[derive(Clone, Copy, Debug)]
pub struct SosOptions {
    max_columns: usize,
    max_iterations: usize,
    max_denominator: u32,
    polynomial: Option<PolynomialLimits>,
    sparsity: SosSparsity,
    preordering: bool,
}

impl SosOptions {
    /// Constructs search options with positive column, iteration and denominator limits.
    /// The denominator bound applies to the rounding grid and the free Gram
    /// coordinates, not to the coefficients of the reconstructed certificate.
    pub const fn new(max_columns: usize, max_iterations: usize, max_denominator: u32) -> Self {
        Self {
            max_columns,
            max_iterations,
            max_denominator,
            polynomial: None,
            sparsity: SosSparsity::Auto,
            preordering: false,
        }
    }

    /// Remove search budgets while retaining arithmetic and allocation checks.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self::new(usize::MAX, usize::MAX, u32::MAX)
    }

    /// Set exact polynomial budgets, including work per relaxation.
    #[must_use]
    pub const fn with_polynomial_limits(mut self, limits: PolynomialLimits) -> Self {
        self.polynomial = Some(limits);
        self
    }

    /// Maximum exact work per relaxation or fallback attempt, not a time limit.
    #[must_use]
    pub const fn with_max_steps(self, max_steps: usize) -> Self {
        self.with_polynomial_limits(self.polynomial_limits().with_max_steps(max_steps))
    }

    /// Add degree-admissible square-free products of the input inequalities.
    #[must_use]
    pub const fn with_preordering(mut self, enabled: bool) -> Self {
        self.preordering = enabled;
        self
    }

    /// Choose the weighted Gram block pattern for SOS or Putinar search.
    #[must_use]
    pub const fn with_sparsity(mut self, sparsity: SosSparsity) -> Self {
        self.sparsity = sparsity;
        self
    }

    fn scalar_blocks(
        self,
        target: &Terms,
        multiplier: &Multiplier,
        work: &mut Work,
    ) -> Result<sparsity::Blocks> {
        let [blocks] = exact_array(self.sparsity.blocks(
            target,
            &[],
            std::slice::from_ref(multiplier),
            self.max_columns,
            work,
        )?);
        Ok(blocks)
    }

    const fn polynomial_limits(self) -> PolynomialLimits {
        match self.polynomial {
            Some(limits) => limits,
            None => PolynomialLimits::unbounded(),
        }
    }

    fn work(self) -> Work {
        Work::new(self.polynomial_limits())
    }

    fn completion_limits(self) -> Option<CadLimits> {
        let defaults = Self::default();
        if self.polynomial.is_some()
            || self.max_columns != defaults.max_columns
            || self.max_iterations != defaults.max_iterations
            || self.max_denominator != defaults.max_denominator
            || self.sparsity != SosSparsity::Auto
            || self.preordering
        {
            return None;
        }

        // Only try direct Gram completion. Leave free coordinates to the sparse
        // solver instead of starting the unbounded rational grid or a dense LP.
        let limits = CadLimits::default();
        let elimination = limits
            .elimination_limits()
            .with_max_sylvester_dimension(self.max_columns.isqrt());
        Some(
            limits
                .with_sos_search(0, 0)
                .with_elimination_limits(elimination)
                .with_max_steps(self.polynomial_limits().max_steps()),
        )
    }
}

impl Default for SosOptions {
    fn default() -> Self {
        Self::unbounded()
    }
}

/// Invalid inputs or resource limits encountered by certificate search or verification.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum SosError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("SOS workspace would exceed 1 GiB")]
    AllocationLimit,
    #[error("invalid SOS options: {0}")]
    Options(&'static str),
    #[error("invalid SOS input: {0}")]
    Input(&'static str),
    #[error("SOS degree exceeds the u32 exponent range")]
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
    Gram(#[from] GeometryError),
}

pub type Result<T> = std::result::Result<T, SosError>;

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
    ) -> Result<bool> {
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
    ) -> Result<bool> {
        let value = terms_in(&self.function, variables);
        let dynamics_degree = dynamics.iter().map(degree).max().unwrap_or(0);
        degree(&value)
            .checked_add(dynamics_degree.saturating_sub(1))
            .ok_or(SosError::DegreeLimit)?;

        if value.contains_key(&vec![0; variables.len()]) {
            return Ok(false);
        }
        let margin = polynomial_from_terms(variables, norm_terms(variables.len(), epsilon))?;
        let value_sos = expand_sos(&self.value_sos, work)?;
        let expanded_value = work.add(&margin, &value_sos)?;
        let derivative = polynomial_from_terms(variables, negative_lie(&value, dynamics, work)?)?;
        let expanded_decrease = expand_sos(&self.decrease_sos, work)?;
        Ok(same_polynomial(&self.function, &expanded_value, work)?
            && same_polynomial(&derivative, &expanded_decrease, work)?)
    }
}

fn attempt<T>(result: Result<Option<T>>) -> Result<Option<T>> {
    match result {
        Ok(value) => Ok(value),
        Err(
            SosError::ColumnLimit(_)
            | SosError::AllocationLimit
            | SosError::NumericalRange
            | SosError::Expansion(ExpansionError::Limit(_))
            | SosError::Gram(GeometryError::ResourceLimit { .. }),
        ) => Ok(None),
        Err(error) => Err(error),
    }
}

/// Auto searches sparse term graphs before a full Gram relaxation. Univariate
/// inputs first get an exact repeated-factor lift with default options.
/// `Ok(None)` means no certificate was found, not a proof of non-SOS.
pub fn decompose_sos(
    polynomial: &Polynomial,
    options: SosOptions,
) -> Result<Option<SosCertificate>> {
    validate_options(options)?;
    validate_polynomial(polynomial, &mut options.work())?;
    let degree = polynomial_degree(polynomial);
    if !degree.is_multiple_of(2) {
        return Ok(None);
    }
    let size = (degree / 2) as usize + 1;
    let univariate_lift =
        polynomial.variables().len() == 1 && check_workspace::<BigRational>(size, size).is_ok();
    if options.sparsity == SosSparsity::Auto && !univariate_lift {
        let mut work = options.work();
        let centered =
            binomial::search(polynomial.variables(), polynomial, &[], options, &mut work);
        if let Some(cert) = scalar_attempt(polynomial, centered, &mut work)? {
            return Ok(Some(cert));
        }
    }
    // The univariate lift uses a dense (d/2+1)-square Gram matrix. Multivariate
    // searches must reach Newton and term sparsity before any dense completion.
    if univariate_lift && let Some(limits) = options.completion_limits() {
        match exact::decompose_sos(polynomial, limits) {
            Ok(exact::SosDecomposition::Certified(gram)) => {
                if let Ok(Some(proof)) = gram.factor(limits) {
                    return Ok(Some(proof));
                }
            }
            Ok(exact::SosDecomposition::NotSos) => return Ok(None),
            Ok(exact::SosDecomposition::Undetermined) | Err(_) => {}
        }
        symrs_core::check_cancelled()?;
    }
    decompose_sos_with_hermitian_pairs(polynomial, &[], options)
}

pub(super) fn decompose_sos_with_hermitian_pairs(
    polynomial: &Polynomial,
    hermitian_pairs: &[(usize, usize)],
    options: SosOptions,
) -> Result<Option<SosCertificate>> {
    let mut work = options.work();
    let Some((target, multiplier)) = sos_basis(polynomial, options, &mut work)? else {
        return Ok(None);
    };
    solve_sos(
        polynomial,
        hermitian_pairs,
        options,
        target,
        multiplier,
        &mut work,
    )
}

fn solve_sos(
    polynomial: &Polynomial,
    hermitian_pairs: &[(usize, usize)],
    options: SosOptions,
    target: Terms,
    multiplier: Multiplier,
    work: &mut Work,
) -> Result<Option<SosCertificate>> {
    if options.sparsity == SosSparsity::Auto && hermitian_pairs.is_empty() {
        let mut budget = options.work();
        let rays = binomial::on_newton(
            polynomial.variables(),
            &target,
            &multiplier,
            options,
            &mut budget,
        );
        if let Some(cert) = scalar_attempt(polynomial, rays, &mut budget)? {
            return Ok(Some(cert));
        }
    }
    let problem = Problem::new(polynomial.variables(), target, options)
        .with_hermitian_pairs(hermitian_pairs.to_vec());
    problem.solve_weighted(vec![multiplier], work, |solution, work| {
        let (grams, free) = solution.into_parts();
        assert!(free.is_empty());
        certify_scalar(polynomial, grams, work)
    })
}

fn scalar_attempt(
    polynomial: &Polynomial,
    grams: Result<Option<Vec<SosCertificate>>>,
    work: &mut Work,
) -> Result<Option<SosCertificate>> {
    attempt(grams.and_then(|candidate| {
        candidate
            .map(|g| certify_scalar(polynomial, g, work))
            .transpose()
    }))
}

fn certify_scalar(
    polynomial: &Polynomial,
    grams: Vec<SosCertificate>,
    work: &mut Work,
) -> Result<SosCertificate> {
    let [certificate] = exact_array(grams);
    let expanded = expand_sos(&certificate, work)?;
    assert!(
        same_polynomial(polynomial, &expanded, work)?,
        "SOS affine matching produced a different polynomial"
    );
    Ok(certificate)
}

/// Inspect the monomial blocks used for a term-sparse SOS relaxation, without
/// solving the SDP. `Auto` reports its first (chordal) pattern. `Components`
/// completes support graph components; `Dense` returns the full Newton basis.
/// An odd-degree or zero target has no candidate blocks.
pub fn tssos_blocks(polynomial: &Polynomial, options: SosOptions) -> Result<Vec<Vec<Polynomial>>> {
    let mut work = options.work();
    let Some((target, multiplier)) = sos_basis(polynomial, options, &mut work)? else {
        return Ok(Vec::new());
    };
    options
        .scalar_blocks(&target, &multiplier, &mut work)?
        .into_iter()
        .map(|block| {
            block
                .into_iter()
                .map(|index| Ok(work.monomial(polynomial.variables(), &multiplier.basis[index])?))
                .collect()
        })
        .collect()
}

fn sos_basis(
    polynomial: &Polynomial,
    options: SosOptions,
    work: &mut Work,
) -> Result<Option<(Terms, Multiplier)>> {
    validate_options(options)?;
    validate_polynomial(polynomial, work)?;
    let variables = polynomial.variables();
    validate_variables(variables)?;
    let target = terms_in(polynomial, variables);
    if !degree(&target).is_multiple_of(2) {
        return Ok(None);
    }
    let basis = newton(&target, options.max_columns, work)?;
    let factor = Terms::from([(vec![0; variables.len()], BigRational::one())]);
    Ok(Some((target, Multiplier { basis, factor })))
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
) -> Result<Option<LyapunovCertificate>> {
    validate_options(options)?;
    if degree_bound < 2 {
        return Err(SosError::Input("Lyapunov degree must be at least two"));
    }
    let mut work = options.work();
    let dynamics = validate_dynamics(variables, dynamics, epsilon, &mut work)?;
    let bound = 2 * (degree_bound / 2);
    let dynamics_degree = dynamics
        .iter()
        .map(degree)
        .max()
        .expect("one dynamic per state");
    let derivative_bound = bound
        .checked_add(dynamics_degree.saturating_sub(1))
        .ok_or(SosError::DegreeLimit)?;

    let margin = norm_terms(variables.len(), epsilon);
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
    let margin = polynomial_from_terms(variables, margin)?;
    let value = expand_sos(&value_sos, &mut work)?;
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

fn validate_options(options: SosOptions) -> Result<()> {
    symrs_core::check_cancelled()?;
    if options.polynomial_limits().max_steps() == 0 {
        return Err(SosError::Options("max_steps must be positive"));
    }
    if options.max_columns == 0 {
        return Err(SosError::Options("max_columns must be positive"));
    }
    if options.max_iterations == 0 {
        return Err(SosError::Options("max_iterations must be positive"));
    }
    if options.max_denominator == 0 {
        return Err(SosError::Options("max_denominator must be positive"));
    }
    Ok(())
}

// Search budgets may be disabled, but a single dense workspace must still fit.
fn check_workspace<T>(rows: usize, columns: usize) -> Result<()> {
    let entries = rows.checked_mul(columns).ok_or(SosError::AllocationLimit)?;
    if entries > (1 << 30) / size_of::<T>() {
        return Err(SosError::AllocationLimit);
    }
    Ok(())
}

fn gram_columns(n: usize) -> Result<usize> {
    n.checked_add(1)
        .and_then(|next| n.checked_mul(next))
        .map(|twice| twice / 2)
        .ok_or(SosError::AllocationLimit)
}

fn validate_dynamics(
    variables: &[Symbol],
    dynamics: &[Polynomial],
    epsilon: &BigRational,
    work: &mut Work,
) -> Result<Vec<Terms>> {
    validate_variables(variables)?;
    if variables.is_empty() || variables.len() != dynamics.len() {
        return Err(SosError::Input(
            "one dynamic per nonempty state list is required",
        ));
    }
    if !epsilon.denom().is_positive() || !epsilon.is_positive() {
        return Err(SosError::Input("epsilon must be a positive rational"));
    }
    work.check_coefficient(epsilon)?;
    check_workspace::<u32>(variables.len(), variables.len())?;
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

fn negative_lie(value: &Terms, dynamics: &[Terms], work: &mut Work) -> Result<Terms> {
    let mut result: Terms = Terms::new();
    for (powers, coefficient) in value {
        for (powers, entry) in negative_lie_monomial(powers, dynamics, work)? {
            *result.entry(powers).or_default() += coefficient * entry;
        }
    }
    result.retain(|_, c| !c.is_zero());
    Ok(result)
}

fn negative_lie_monomial(powers: &[u32], dynamics: &[Terms], work: &mut Work) -> Result<Terms> {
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
            symrs_core::check_cancelled()?;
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

fn expand_sos(certificate: &SosCertificate, work: &mut Work) -> Result<Polynomial> {
    let mut result = Polynomial::zero();
    for (weight, square) in certificate.weighted_squares() {
        let term = work.mul(square, square)?;
        let weighted = work.scale(&term, weight.clone())?;
        result = work.add(&result, &weighted)?;
    }
    Ok(result)
}

fn same_polynomial(a: &Polynomial, b: &Polynomial, work: &mut Work) -> Result<bool> {
    Ok(work.sub(a, b)?.is_zero())
}

fn exact_array<T, const N: usize>(items: Vec<T>) -> [T; N] {
    items
        .try_into()
        .unwrap_or_else(|_| panic!("expected {N} Gram blocks"))
}

fn new_work() -> Work {
    SosOptions::default().work()
}

#[cfg(test)]
mod tests;
