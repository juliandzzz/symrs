//! Projectively saturated Landau incidence and exact kinematic elimination.

use std::collections::{BTreeSet, HashMap, hash_map::Entry};
use std::time::{Duration, Instant};

use symrs_algebra::{
    CompactPoly, GroebnerBasisError, ModuleIdealError, ModuleIdealLimits, Polynomial,
    PolynomialError, PolynomialIdeal,
    commutative::CommutativeAlgebraError,
    multivariate_factorization::{
        MultivariateFactorizationError, MultivariateFactorizationLimits,
        MultivariateFactorizationOutcome, MultivariateFactorizationResourceLimit,
        factor_multivariate_polynomial_with_limits,
    },
};
use symrs_core::{Expr, Symbol};
use thiserror::Error;

use super::schwinger::LandauRing;
use crate::graph::SymanzikPolynomials;

/// The Landau equations defining a candidate kinematic singularity.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LandauKind {
    /// A finite pinch with every parameter active.
    Leading,
    /// A finite pinch on a proper parameter support.
    Subleading,
    /// A candidate on the first Symanzik hypersurface `U = 0`.
    SecondType,
}

/// A kinematic zero set over the rational input ring.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LandauLocus {
    /// A single monic irreducible equation over the rationals.
    Hypersurface(Polynomial),
    /// Simultaneous equations for the residual locus of codimension at least two.
    /// Their common zero set can be reducible; the equations are not individual
    /// hypersurfaces of the Landau locus.
    JointZeroSet(Vec<Polynomial>),
}

/// A proper projected locus and the support that produces it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LandauSingularity {
    kind: LandauKind,
    active_indices: Vec<usize>,
    locus: LandauLocus,
}

impl LandauSingularity {
    pub fn kind(&self) -> LandauKind {
        self.kind
    }

    /// Zero-based indices in [`SymanzikPolynomials::parameters`] order.
    pub fn active_indices(&self) -> &[usize] {
        &self.active_indices
    }

    pub fn locus(&self) -> &LandauLocus {
        &self.locus
    }
}

/// Work limits for exact Landau elimination.
#[derive(Clone, Copy, Debug)]
pub struct LandauLimits {
    /// Maximum number of nonempty supports to enumerate before any elimination.
    pub max_supports: usize,
    /// Maximum number of distinct incidence projections after chart reuse.
    pub max_projections: usize,
    /// Wall-clock budget checked between supports and algebra operations.
    /// A single Gröbner computation is bounded separately by `ideal`.
    pub timeout: Option<Duration>,
    /// Limits for each ideal operation.
    pub ideal: ModuleIdealLimits,
    /// Limits for each factorization of a projected hypersurface polynomial.
    pub factorization: MultivariateFactorizationLimits,
}

impl Default for LandauLimits {
    fn default() -> Self {
        Self {
            max_supports: (1 << 12) - 1,
            max_projections: 8192,
            timeout: Some(Duration::from_secs(25)),
            ideal: ModuleIdealLimits::default(),
            factorization: MultivariateFactorizationLimits::default(),
        }
        .with_max_steps(200_000)
    }
}

impl LandauLimits {
    /// Removes work budgets while retaining representation and overflow checks.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_supports: usize::MAX,
            max_projections: usize::MAX,
            timeout: None,
            ideal: ModuleIdealLimits {
                groebner: super::MasterCountLimits::unbounded().groebner,
                sparse_matrix: symrs_algebra::SparseMatrixLimits {
                    max_rows: usize::MAX,
                    max_columns: usize::MAX,
                    max_nonzeros: usize::MAX,
                    max_input_entries: usize::MAX,
                    max_field_operations: usize::MAX,
                    max_dense_entries: usize::MAX,
                },
                max_univariate_syzygy_degree: usize::MAX,
            },
            factorization: MultivariateFactorizationLimits {
                max_input_terms: usize::MAX,
                max_variable_slots: usize::MAX,
                max_input_coefficient_bits: u64::MAX,
                max_recombination_subsets: usize::MAX,
                max_image_degree: usize::MAX,
                max_evaluation_points: usize::MAX,
                max_lift_work: usize::MAX,
                univariate: symrs_algebra::FactorizationLimits {
                    max_degree: usize::MAX,
                    max_coefficient_bits: u64::MAX,
                    max_prime_candidates: usize::MAX,
                    max_lift_modulus_bits: u64::MAX,
                    max_recombination_subsets: usize::MAX,
                    max_factorization_nodes: usize::MAX,
                },
            },
        }
    }

    #[must_use]
    pub const fn with_max_supports(mut self, max_supports: usize) -> Self {
        self.max_supports = max_supports;
        self
    }

    #[must_use]
    pub const fn with_max_projections(mut self, max_projections: usize) -> Self {
        self.max_projections = max_projections;
        self
    }

    /// Bound leading-term reduction steps in each Gröbner computation.
    #[must_use]
    pub const fn with_max_steps(mut self, max_steps: usize) -> Self {
        self.ideal.groebner = self.ideal.groebner.with_max_reduction_steps(max_steps);
        self
    }

    #[must_use]
    pub const fn with_timeout(mut self, timeout: Option<Duration>) -> Self {
        self.timeout = timeout;
        self
    }

    #[must_use]
    pub const fn with_ideal(mut self, ideal: ModuleIdealLimits) -> Self {
        self.ideal = ideal;
        self
    }

    #[must_use]
    pub const fn with_factorization(
        mut self,
        factorization: MultivariateFactorizationLimits,
    ) -> Self {
        self.factorization = factorization;
        self
    }
}

/// Exact analysis failed; no partial list of loci is returned.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum LandauError {
    /// The caller interrupted computation or its deadline elapsed.
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("{parameters} Schwinger parameters exceed the Landau support limit of {limit}")]
    SupportLimit { parameters: usize, limit: usize },
    #[error("Landau projection limit ({limit}) reached on support {support:#x}")]
    ProjectionLimit { limit: usize, support: usize },
    #[error("Landau analysis exhausted its {timeout:?} budget on support {support:#x}")]
    Timeout { timeout: Duration, support: usize },
    #[error("Landau projection on support {support:#x} ({kind:?}) failed: {source}")]
    Projection {
        support: usize,
        kind: LandauKind,
        source: GroebnerBasisError,
    },
    #[error(transparent)]
    Polynomial(#[from] PolynomialError),
    #[error(transparent)]
    Ideal(#[from] ModuleIdealError),
    #[error(transparent)]
    Elimination(#[from] CommutativeAlgebraError),
    #[error(transparent)]
    Factorization(#[from] MultivariateFactorizationError),
    #[error("Landau hypersurface factorization exhausted its work limit: {0:?}")]
    FactorizationLimit(MultivariateFactorizationResourceLimit),
}

/// Computes proper algebraic Landau loci with the default work limits (up to
/// 4,095 nonempty supports).
///
/// For each support, set inactive parameters to zero and require all active
/// parameters to be nonzero. Finite pinches solve `F = 0` and the active
/// `∂F = 0` equations with `U ≠ 0`. One-loop second-type candidates solve
/// `U = F = 0` with `∂F` proportional to `∂U` on that same support. At higher
/// loop order the second-type output instead denotes the raw system
/// `U = F = 0, ∂F = 0`, not a complete discriminant of the boundary at infinity.
///
/// The output gives Zariski closures of projections, not a physical-sheet
/// test: it does not impose reality, positivity, or a kinematic domain beyond
/// the given input polynomials. Empty and full-space projections are omitted.
/// Supports with identically zero restricted `U` are omitted: setting those
/// parameters to zero lowers the loop rank rather than selecting a regular
/// boundary `U = 0`. If the restricted `F` vanishes identically, the support
/// imposes no kinematic restriction and is omitted. Coincident loci from
/// different supports or systems are returned separately.
///
/// # Errors
/// Returns an error if support enumeration, certified elimination, or exact
/// factorization cannot finish within the work limits, or arithmetic fails.
pub fn landau_singularities(
    symanzik: &SymanzikPolynomials,
) -> Result<Vec<LandauSingularity>, LandauError> {
    landau_singularities_with_limits(symanzik, LandauLimits::default())
}

/// Computes the loci of [`landau_singularities`] with explicit work limits.
///
/// # Errors
/// Returns the same errors as [`landau_singularities`] under the supplied limits.
pub fn landau_singularities_with_limits(
    symanzik: &SymanzikPolynomials,
    limits: LandauLimits,
) -> Result<Vec<LandauSingularity>, LandauError> {
    symrs_core::check_cancelled()?;
    let parameters: Vec<_> = symanzik.parameters().collect();
    let Some((loop_order, ring)) = symanzik.landau_ring(&parameters) else {
        return Ok(Vec::new());
    };
    let support_count = support_count(parameters.len(), limits.max_supports)?;
    let mut system = LandauSystem {
        ring,
        loop_order,
        limits,
        start: Instant::now(),
        projections: 0,
    };
    let mut singularities = Vec::new();
    let mut charts = HashMap::new();
    for support in 1..=support_count {
        system.check_time(support)?;
        let active_indices: Vec<_> = (0..parameters.len())
            .filter(|i| support & (1 << i) != 0)
            .collect();
        if (active_indices.len() as u64) < loop_order {
            continue;
        }
        let active: Vec<_> = active_indices.iter().map(|&i| parameters[i]).collect();
        let Some(chart) = system.ring.chart(&active) else {
            continue;
        };
        let finite_kind = if support == support_count {
            LandauKind::Leading
        } else {
            LandauKind::Subleading
        };
        let loci = match charts.entry(chart) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => {
                let (u, f) = entry.key();
                let loci = system.analyze_support(support, finite_kind, u, f)?;
                entry.insert(loci)
            }
        };
        singularities.extend(loci.iter().map(|(kind, locus)| LandauSingularity {
            kind: *kind,
            active_indices: active_indices.clone(),
            locus: locus.clone(),
        }));
    }
    system.check_time(support_count)?;
    Ok(singularities)
}

fn support_count(parameters: usize, limit: usize) -> Result<usize, LandauError> {
    let overflow = LandauError::SupportLimit { parameters, limit };
    if parameters > usize::BITS as usize {
        return Err(overflow);
    }
    let count = 1usize
        .checked_shl(parameters as u32)
        .map_or(usize::MAX, |end| end - 1);
    if count > limit {
        return Err(overflow);
    }
    Ok(count)
}

struct LandauSystem<'a> {
    ring: LandauRing<'a>,
    loop_order: u64,
    limits: LandauLimits,
    start: Instant,
    projections: usize,
}

impl LandauSystem<'_> {
    fn check_time(&self, support: usize) -> Result<(), LandauError> {
        symrs_core::check_cancelled()?;
        if let Some(timeout) = self.limits.timeout
            && self.start.elapsed() >= timeout
        {
            return Err(LandauError::Timeout { timeout, support });
        }
        Ok(())
    }

    fn analyze_support(
        &mut self,
        support: usize,
        finite_kind: LandauKind,
        u: &Polynomial,
        f: &Polynomial,
    ) -> Result<Vec<(LandauKind, LandauLocus)>, LandauError> {
        let free = u.variables();
        // Use the entire homogeneous gradient instead of F and all but one
        // derivative. Euler recovers F, and the degree drops by one.
        let mut gradient: Vec<_> = free.iter().map(|x| f.partial_derivative(x)).collect();
        gradient.push(anchor_derivative(f, free.len(), self.loop_order + 1));
        let mut du: Vec<_> = free.iter().map(|x| u.partial_derivative(x)).collect();
        du.push(anchor_derivative(u, free.len(), self.loop_order));
        if self.loop_order > 1 {
            cancel_path_gradients(&mut gradient, &du)?;
        }
        let torus = Expr::mul(free.iter().map(symbol_expr));
        let monomial_u = u.term_count() == 1;
        let nonzero = if monomial_u {
            torus.clone()
        } else {
            Expr::mul([torus.clone(), u.to_expr()])
        };
        let mut loci = self.project(support, finite_kind, gradient.clone(), nonzero)?;
        if !monomial_u {
            if self.loop_order == 1 {
                gradient = constrained_one_loop_gradient(gradient, du)?;
            }
            gradient.push(u.clone());
            loci.extend(self.project(support, LandauKind::SecondType, gradient, torus)?);
        }
        Ok(loci)
    }

    fn project(
        &mut self,
        support: usize,
        kind: LandauKind,
        mut generators: Vec<Polynomial>,
        nonzero: Expr,
    ) -> Result<Vec<(LandauKind, LandauLocus)>, LandauError> {
        generators.retain(|p| !p.is_zero());
        if generators.iter().any(|p| self.ring.is_torus_unit(p)) {
            return Ok(Vec::new());
        }
        self.check_time(support)?;
        if self.projections == self.limits.max_projections {
            return Err(LandauError::ProjectionLimit {
                limit: self.limits.max_projections,
                support,
            });
        }
        self.projections += 1;
        // Saturate on the torus before eliminating. The chart symbols sort
        // before every kinematic symbol, so no reordered second basis is needed.
        generators.push(self.ring.inverse_relation(nonzero)?);
        let equations = self
            .ring
            .contract(
                generators,
                self.limits.ideal.groebner,
                kind == LandauKind::SecondType && self.loop_order > 1,
            )
            .map_err(|source| LandauError::Projection {
                support,
                kind,
                source,
            })?;
        self.check_time(support)?;
        if equations.iter().any(|p| p.variables().is_empty()) {
            return Ok(Vec::new());
        }
        let loci = match equations.as_slice() {
            [] => Vec::new(),
            [p] => hypersurfaces(p, self.limits.factorization)?,
            _ => {
                let variables: BTreeSet<_> = equations
                    .iter()
                    .flat_map(|p| p.variables())
                    .cloned()
                    .collect();
                let ideal =
                    PolynomialIdeal::new_with_limits(equations, variables, self.limits.ideal)?;
                projected_loci(&ideal, self.limits)?
            }
        };
        Ok(loci.into_iter().map(|locus| (kind, locus)).collect())
    }
}

// The exponent of the omitted anchor in a homogeneous form is determined
// by its total Schwinger degree. Kinematic symbols do not contribute.
fn anchor_derivative(p: &Polynomial, free: usize, degree: u64) -> Polynomial {
    let mut derivative = p.clone();
    derivative.terms.retain(|powers, coefficient| {
        let exponent = degree - powers.0[..free].iter().copied().map(u64::from).sum::<u64>();
        *coefficient *= num_bigint::BigInt::from(exponent);
        exponent != 0
    });
    derivative
}

// On a series path, equal ∂U rows give ∂F rows with the same dense mass term.
// Subtract a retained pivot only when it shortens the row. This is a unimodular
// operation; in particular, it does not divide by a possible threshold.
fn cancel_path_gradients(
    gradient: &mut [Polynomial],
    du: &[Polynomial],
) -> Result<(), LandauError> {
    for i in 0..gradient.len() {
        symrs_core::check_cancelled()?;
        if let Some(j) = (0..i).find(|j| du[*j] == du[i]) {
            let difference = Polynomial::from_expr(&Expr::add([
                gradient[i].to_expr(),
                Expr::mul([Expr::integer(-1), gradient[j].to_expr()]),
            ]))?;
            if difference.term_count() < gradient[i].term_count() {
                gradient[i] = difference;
            }
        }
    }
    gradient.sort_by_key(Polynomial::term_count);
    Ok(())
}

fn constrained_one_loop_gradient(
    mut gradient: Vec<Polynomial>,
    mut du: Vec<Polynomial>,
) -> Result<Vec<Polynomial>, LandauError> {
    // Each nonzero derivative of one-loop U is exactly 1. Subtract the
    // common multiplier on the cycle, retaining bridge derivatives unchanged.
    let pivot = du
        .iter()
        .position(|p| !p.is_zero())
        .expect("cycle coordinate");
    let negative = Expr::mul([Expr::integer(-1), gradient.swap_remove(pivot).to_expr()]);
    du.swap_remove(pivot);
    for (p, derivative) in gradient.iter_mut().zip(du) {
        symrs_core::check_cancelled()?;
        if !derivative.is_zero() {
            *p = Polynomial::from_expr(&Expr::add([p.to_expr(), negative.clone()]))?;
        }
    }
    Ok(gradient)
}

fn symbol_expr(variable: &Symbol) -> Expr {
    Expr::symbol(variable.name())
}

fn projected_loci(
    ideal: &PolynomialIdeal,
    limits: LandauLimits,
) -> Result<Vec<LandauLocus>, LandauError> {
    if ideal.is_zero() || ideal.is_unit_ideal() {
        return Ok(Vec::new());
    }
    let equations = ideal.generators();
    let [first, rest @ ..] = equations.as_slice() else {
        unreachable!("a nonzero ideal has a generator");
    };
    if rest.is_empty() {
        return hypersurfaces(first, limits.factorization);
    }
    let mut common = CompactPoly::from_polynomial(first).0;
    for equation in rest {
        symrs_core::check_cancelled()?;
        common = common.gcd_zp64(&CompactPoly::from_polynomial(equation).0)?;
        if common
            .to_polynomial()
            .terms()
            .all(|(powers, _)| powers.iter().all(|&power| power == 0))
        {
            return Ok(vec![LandauLocus::JointZeroSet(equations)]);
        }
    }

    // A prime of height one is principal: its equation divides every generator.
    // Saturation by their gcd removes precisely the components already reported
    // as hypersurfaces and retains the closure of the rest.
    let common = common.to_polynomial();
    let mut loci = hypersurfaces(&common, limits.factorization)?;
    let residual = ideal.saturate_with_limits(&common, limits.ideal)?;
    if !residual.is_unit_ideal() {
        loci.push(LandauLocus::JointZeroSet(residual.generators()));
    }
    Ok(loci)
}

fn hypersurfaces(
    polynomial: &Polynomial,
    limits: MultivariateFactorizationLimits,
) -> Result<Vec<LandauLocus>, LandauError> {
    symrs_core::check_cancelled()?;
    match factor_multivariate_polynomial_with_limits(polynomial, limits)? {
        MultivariateFactorizationOutcome::Complete(factorization) => Ok(factorization
            .factors()
            .iter()
            .map(|factor| LandauLocus::Hypersurface(factor.polynomial().clone()))
            .collect()),
        MultivariateFactorizationOutcome::ResourceExhausted(limit) => {
            Err(LandauError::FactorizationLimit(limit))
        }
        MultivariateFactorizationOutcome::Zero => unreachable!("nonzero eliminant"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn separates_hypersurfaces_from_joint_residual_locus() {
        let [x, y, z] =
            ["x", "y", "z"].map(|name| Polynomial::from_expr(&Expr::symbol(name)).unwrap());
        let ideal = PolynomialIdeal::new(
            [x.mul(&y).unwrap(), x.mul(&z).unwrap()],
            [
                x.variables()[0].clone(),
                y.variables()[0].clone(),
                z.variables()[0].clone(),
            ],
        )
        .unwrap();
        let loci = projected_loci(&ideal, LandauLimits::default()).unwrap();
        let [
            LandauLocus::Hypersurface(factor),
            LandauLocus::JointZeroSet(equations),
        ] = loci.as_slice()
        else {
            panic!("expected a hypersurface and residual locus, got {loci:?}");
        };
        assert_eq!(factor, &x);
        assert_eq!(equations.len(), 2);
        assert!(equations.contains(&y));
        assert!(equations.contains(&z));
    }
}
