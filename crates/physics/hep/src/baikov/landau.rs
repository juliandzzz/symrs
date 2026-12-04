//! Projectively saturated Landau incidence and exact kinematic elimination.

use symrs_algebra::{
    CompactPoly, ModuleIdealError, ModuleIdealLimits, Polynomial, PolynomialError, PolynomialIdeal,
    commutative::CommutativeAlgebraError,
    multivariate_factorization::{
        MultivariateFactorizationError, MultivariateFactorizationLimits,
        MultivariateFactorizationOutcome, MultivariateFactorizationResourceLimit,
        factor_multivariate_polynomial_with_limits,
    },
};
use symrs_core::{Expr, Symbol};
use thiserror::Error;

use super::partial_derivative;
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
    /// Limits for each ideal operation.
    pub ideal: ModuleIdealLimits,
    /// Limits for each factorization of a projected hypersurface polynomial.
    pub factorization: MultivariateFactorizationLimits,
}

impl Default for LandauLimits {
    fn default() -> Self {
        Self {
            max_supports: (1 << 12) - 1,
            ideal: ModuleIdealLimits::default(),
            factorization: MultivariateFactorizationLimits::default(),
        }
    }
}

/// Exact analysis failed; no partial list of loci is returned.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum LandauError {
    #[error("{parameters} Schwinger parameters exceed the Landau support limit of {limit}")]
    SupportLimit { parameters: usize, limit: usize },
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
    let parameters: Vec<_> = symanzik.parameters().collect();
    let Some((loop_order, kinematics)) = symanzik.landau_kinematics(&parameters) else {
        return Ok(Vec::new());
    };
    let support_count = support_count(parameters.len(), limits.max_supports)?;
    let inverse = (0..=kinematics.len())
        .map(|index| Symbol::new(format!("symrs::landau::inverse::{index}")))
        .find(|candidate| kinematics.binary_search(candidate).is_err())
        .expect("one of n + 1 distinct symbols is fresh");
    let system = LandauSystem {
        symanzik,
        parameters,
        kinematics,
        inverse,
        one_loop: loop_order == 1,
        limits,
    };
    let mut singularities = Vec::new();
    for support in 1..=support_count {
        system.analyze_support(support, &mut singularities)?;
    }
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
    symanzik: &'a SymanzikPolynomials,
    parameters: Vec<&'a Symbol>,
    kinematics: Vec<Symbol>,
    inverse: Symbol,
    one_loop: bool,
    limits: LandauLimits,
}

impl LandauSystem<'_> {
    fn analyze_support(
        &self,
        support: usize,
        singularities: &mut Vec<LandauSingularity>,
    ) -> Result<(), LandauError> {
        let mut active_indices = Vec::new();
        let mut active = Vec::new();
        let mut inactive = Vec::new();
        for (index, &parameter) in self.parameters.iter().enumerate() {
            if support & (1 << index) != 0 {
                active_indices.push(index);
                active.push(parameter);
            } else {
                inactive.push(parameter);
            }
        }
        let (&anchor, free) = active.split_first().expect("nonempty support");
        let Some((u, f)) = self.symanzik.projective_landau_chart(anchor, &inactive)? else {
            return Ok(());
        };

        // One chart covers the entire support torus. Euler's identity recovers
        // the anchor derivative from F and the derivatives in this chart.
        let gradient: Vec<_> = free
            .iter()
            .map(|variable| partial_derivative(&f, variable).to_expr())
            .collect();
        let torus = Expr::mul(free.iter().map(|variable| symbol_expr(variable)));
        let finite = self.project(
            std::iter::once(f.to_expr()).chain(gradient.iter().cloned()),
            Expr::mul([torus.clone(), u.to_expr()]),
            free,
        )?;
        let finite_kind = if inactive.is_empty() {
            LandauKind::Leading
        } else {
            LandauKind::Subleading
        };
        singularities.extend(finite.into_iter().map(|locus| LandauSingularity {
            kind: finite_kind,
            active_indices: active_indices.clone(),
            locus,
        }));

        if !u.variables().is_empty() {
            let gradient = if self.one_loop {
                constrained_one_loop_gradient(&u, free, &gradient)
            } else {
                gradient
            };
            let second = self.project(
                [u.to_expr(), f.to_expr()].into_iter().chain(gradient),
                torus,
                free,
            )?;
            singularities.extend(second.into_iter().map(|locus| LandauSingularity {
                kind: LandauKind::SecondType,
                active_indices: active_indices.clone(),
                locus,
            }));
        }
        Ok(())
    }

    fn project(
        &self,
        equations: impl IntoIterator<Item = Expr>,
        nonzero: Expr,
        free: &[&Symbol],
    ) -> Result<Vec<LandauLocus>, LandauError> {
        // The inverse relation imposes the full nonvanishing condition before
        // elimination, so coordinate-boundary solutions cannot seed new loci.
        let inverse_relation = Expr::add([
            Expr::mul([symbol_expr(&self.inverse), nonzero]),
            Expr::integer(-1),
        ]);
        let generators = equations
            .into_iter()
            .chain(std::iter::once(inverse_relation))
            .map(|equation| Polynomial::from_expr(&equation))
            .collect::<Result<Vec<_>, _>>()?;
        let eliminated: Vec<_> = free
            .iter()
            .copied()
            .chain(std::iter::once(&self.inverse))
            .cloned()
            .collect();
        let ring = self.kinematics.iter().chain(&eliminated).cloned();
        let ideal = PolynomialIdeal::new_with_limits(generators, ring, self.limits.ideal)?;
        let projected = ideal.eliminate_with_limits(&eliminated, self.limits.ideal)?;
        projected_loci(&projected, self.limits)
    }
}

fn constrained_one_loop_gradient(u: &Polynomial, free: &[&Symbol], gradient: &[Expr]) -> Vec<Expr> {
    // The one-loop U is the sum of the cycle parameters, with coefficient 1.
    // Choose a free cycle coordinate to solve for the common multiplier.
    let pivot = free
        .iter()
        .position(|variable| u.variables().contains(variable))
        .expect("nonconstant chart U contains a free cycle coordinate");
    let negative_multiplier = Expr::mul([Expr::integer(-1), gradient[pivot].clone()]);
    free.iter()
        .zip(gradient)
        .enumerate()
        .filter(|(i, _)| *i != pivot)
        .map(|(_, (variable, partial))| {
            if u.variables().contains(variable) {
                Expr::add([partial.clone(), negative_multiplier.clone()])
            } else {
                partial.clone()
            }
        })
        .collect()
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
