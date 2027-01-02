//! Algebraic EOS root enumeration and a strict Gibbs-energy ordering certificate.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use num_rational::BigRational;
use num_traits::Zero;
use symrs::math::ball::{self, BallEvalLimits, RealBall, evaluate_expr};
use symrs::math::high_precision::{BinaryPrecision, HighPrecisionError};
use symrs::math::{
    AlgebraicExpressionRootError, RealAlgebraic, RealAlgebraicError, RealAlgebraicLimits,
    evaluate_real_algebraic_expression, real_roots_of_algebraic_expression,
};
use symrs::{Expr, Symbol};
use thiserror::Error;

use super::eos::{CubicEos, EosError};

#[derive(Clone, Copy, Debug)]
pub struct CompressibilityLimits {
    precision_bits: u32,
    max_refinements: usize,
}

impl Default for CompressibilityLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl CompressibilityLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            precision_bits: 96,
            max_refinements: usize::MAX,
        }
    }

    #[must_use]
    pub const fn with_precision_bits(mut self, bits: u32) -> Self {
        self.precision_bits = bits;
        self
    }

    #[must_use]
    pub const fn with_max_refinements(mut self, refinements: usize) -> Self {
        self.max_refinements = refinements;
        self
    }
}

#[derive(Debug, Error)]
pub enum CompressibilityError {
    #[error("compressibility parameters must be closed exact expressions")]
    OpenReducedParameters,
    #[error("Gibbs ordering requires nonnegative reduced attraction A and covolume B")]
    InvalidReducedParameters,
    #[error("the EOS has no physical compressibility root Z > B")]
    NoPhysicalRoot,
    #[error("the bounds do not certify a unique Gibbs minimum; roots may coexist")]
    UncertifiedGibbsOrdering,
    #[error(transparent)]
    AlgebraicExpression(#[from] AlgebraicExpressionRootError),
    #[error(transparent)]
    Algebraic(#[from] RealAlgebraicError),
    #[error(transparent)]
    Eos(#[from] EosError),
    #[error(transparent)]
    Precision(#[from] HighPrecisionError),
    #[error(transparent)]
    Ball(#[from] ball::Error),
}

#[derive(Clone, Debug)]
pub struct CompressibilityRoot {
    value: RealAlgebraic,
    multiplicity: u32,
}

impl CompressibilityRoot {
    #[must_use]
    pub const fn value(&self) -> &RealAlgebraic {
        &self.value
    }

    #[must_use]
    pub const fn multiplicity(&self) -> u32 {
        self.multiplicity
    }
}

#[derive(Clone, Debug)]
pub struct GibbsRoot {
    root: CompressibilityRoot,
    gibbs_over_rt: RealBall,
}

impl GibbsRoot {
    #[must_use]
    pub const fn root(&self) -> &CompressibilityRoot {
        &self.root
    }

    /// Enclosure of the molar residual Gibbs energy divided by RT.
    #[must_use]
    pub const fn gibbs_over_rt(&self) -> &RealBall {
        &self.gibbs_over_rt
    }
}

#[derive(Clone, Debug)]
pub struct GibbsRootCertificate {
    minimum: GibbsRoot,
    alternatives: Vec<GibbsRoot>,
}

impl GibbsRootCertificate {
    #[must_use]
    pub const fn minimum(&self) -> &GibbsRoot {
        &self.minimum
    }

    /// Every other physical root. Its Gibbs lower bound exceeds the minimum’s upper bound.
    #[must_use]
    pub fn alternatives(&self) -> &[GibbsRoot] {
        &self.alternatives
    }
}

/// Isolates every distinct real root in ascending order, with multiplicities.
/// `a` and `b` are the reduced parameters A and B, given as closed exact real
/// radical expressions. This function does not discard unphysical roots.
pub fn isolate_compressibility_roots(
    eos: CubicEos,
    a: &Expr,
    b: &Expr,
) -> Result<Vec<CompressibilityRoot>, CompressibilityError> {
    if a.free_symbols_iter()
        .chain(b.free_symbols_iter())
        .next()
        .is_some()
    {
        return Err(CompressibilityError::OpenReducedParameters);
    }
    let z = Symbol::new("Z");
    let cubic = eos.compressibility_polynomial(&Expr::symbol(z.name()), a, b);
    Ok(real_roots_of_algebraic_expression(&cubic, &z)?
        .into_iter()
        .map(|(value, multiplicity)| CompressibilityRoot {
            value,
            multiplicity,
        })
        .collect())
}

/// Certifies the strict minimum molar Gibbs energy among all roots at fixed
/// temperature, pressure and composition. The reference ideal gas is the same
/// for all roots; the ordering therefore uses only the residual Gibbs energy.
/// If the strict order is not resolved (including at coexistence), returns an error.
pub fn select_minimum_gibbs_root(
    eos: CubicEos,
    a: &Expr,
    b: &Expr,
    limits: CompressibilityLimits,
) -> Result<GibbsRootCertificate, CompressibilityError> {
    let precision = BinaryPrecision::new(limits.precision_bits)?;
    let algebraic_limits = RealAlgebraicLimits::default();
    let mut algebraic_a = evaluate_real_algebraic_expression(a)?;
    let mut algebraic_b = evaluate_real_algebraic_expression(b)?;
    let mut physical = Vec::new();
    let zero = BigRational::zero();
    let b_sign = algebraic_b.compare_rational_with_limits(&zero, algebraic_limits)?;
    if b_sign == Ordering::Less
        || algebraic_a.compare_rational_with_limits(&zero, algebraic_limits)? == Ordering::Less
    {
        return Err(CompressibilityError::InvalidReducedParameters);
    }
    for root in isolate_compressibility_roots(eos, a, b)? {
        if root
            .value
            .compare_with_limits(&algebraic_b, algebraic_limits)?
            == Ordering::Greater
        {
            physical.push(root);
        }
    }
    if physical.is_empty() {
        return Err(CompressibilityError::NoPhysicalRoot);
    }

    let z = Expr::symbol("Z");
    let reduced_a = Expr::symbol("A");
    let reduced_b = if b_sign == Ordering::Equal {
        Expr::integer(0)
    } else {
        Expr::symbol("B")
    };
    // The exact sign and volume tests above discharge the EOS physical guards.
    // The outward evaluator still checks logarithm and denominator domains.
    let gibbs = eos
        .reduced_residual_gibbs(&z, &reduced_a, &reduced_b)?
        .without_conditions();
    for round in 0..=limits.max_refinements {
        symrs_core::check_cancelled().map_err(ball::Error::from)?;
        let mut bindings = BTreeMap::from([
            (
                Symbol::new("A"),
                enclose_algebraic(&algebraic_a, precision)?,
            ),
            (
                Symbol::new("B"),
                enclose_algebraic(&algebraic_b, precision)?,
            ),
        ]);
        if let Some((minimum, enclosures)) =
            gibbs_order(&gibbs, &physical, &mut bindings, precision)?
        {
            let mut candidates: Vec<_> = physical
                .into_iter()
                .zip(enclosures)
                .map(|(root, gibbs_over_rt)| GibbsRoot {
                    root,
                    gibbs_over_rt,
                })
                .collect();
            return Ok(GibbsRootCertificate {
                minimum: candidates.remove(minimum),
                alternatives: candidates,
            });
        }
        // No finer input bracket is available on the requested binary grid.
        let unit = BigRational::new(1.into(), num_bigint::BigInt::from(1) << precision.bits());
        let mut refined = false;
        if round == limits.max_refinements {
            break;
        }
        for value in [&mut algebraic_a, &mut algebraic_b]
            .into_iter()
            .chain(physical.iter_mut().map(|root| &mut root.value))
        {
            let enclosure = enclose_algebraic(value, precision)?;
            if !enclosure.radius().is_zero() && enclosure.rounded(precision).width() > unit {
                value.refine()?;
                refined = true;
            }
        }
        if !refined {
            break;
        }
    }
    Err(CompressibilityError::UncertifiedGibbsOrdering)
}

fn gibbs_order(
    gibbs: &Expr,
    roots: &[CompressibilityRoot],
    bindings: &mut BTreeMap<Symbol, RealBall>,
    precision: BinaryPrecision,
) -> ball::Result<Option<(usize, Vec<RealBall>)>> {
    let mut energies = Vec::with_capacity(roots.len());
    for root in roots {
        bindings.insert(Symbol::new("Z"), enclose_algebraic(&root.value, precision)?);
        match evaluate_expr(gibbs, precision, bindings, BallEvalLimits::default()) {
            Ok(value) => energies.push(value),
            Err(ball::Error::Domain(_)) => return Ok(None),
            Err(error) => return Err(error),
        }
    }
    Ok(ball::subdivision::strict_minimum(&energies)?.map(|i| (i, energies)))
}

fn enclose_algebraic(value: &RealAlgebraic, precision: BinaryPrecision) -> ball::Result<RealBall> {
    if let Some(rational) = value.exact_rational() {
        return Ok(RealBall::from_rational(&rational, precision));
    }
    let interval = value.isolating_interval();
    RealBall::from_bounds(
        interval.lower().clone(),
        interval.upper().clone(),
        precision,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vdw_three_root_isolation_and_gibbs_ordering() {
        let a = Expr::rational(686, 2025).unwrap();
        let b = Expr::rational(4, 45).unwrap();
        let eos = CubicEos::VanDerWaals;
        let roots = isolate_compressibility_roots(eos, &a, &b).unwrap();
        assert_eq!(roots.len(), 3);
        for (root, numerator) in roots.iter().zip([7, 14, 28]) {
            root.value().verify_certificate().unwrap();
            assert_eq!(root.multiplicity(), 1);
            assert_is_root(root, numerator, 45);
        }
        let certificate =
            select_minimum_gibbs_root(eos, &a, &b, CompressibilityLimits::default()).unwrap();
        assert_is_root(certificate.minimum().root(), 7, 45);
        assert_eq!(certificate.alternatives().len(), 2);
        assert!(
            certificate.alternatives().iter().all(|other| certificate
                .minimum()
                .gibbs_over_rt()
                .upper()
                < other.gibbs_over_rt().lower())
        );
    }

    #[test]
    fn critical_root_preserves_multiplicity_and_zero_b_filters_unphysical_roots() {
        let critical = isolate_compressibility_roots(
            CubicEos::VanDerWaals,
            &Expr::rational(27, 64).unwrap(),
            &Expr::rational(1, 8).unwrap(),
        )
        .unwrap();
        assert_eq!(critical.len(), 1);
        assert_eq!(critical[0].multiplicity(), 3);
        assert_is_root(&critical[0], 3, 8);

        let ideal = select_minimum_gibbs_root(
            CubicEos::PengRobinson,
            &Expr::integer(0),
            &Expr::integer(0),
            CompressibilityLimits::default(),
        )
        .unwrap();
        assert_is_root(ideal.minimum().root(), 1, 1);
        assert!(ideal.alternatives().is_empty());
        assert!(ideal.minimum().gibbs_over_rt().contains_zero());
    }

    #[test]
    fn algebraic_reduced_coefficients_do_not_lose_the_physical_branch() {
        let b = Expr::pow_rational(Expr::integer(2), BigRational::new(1.into(), 2.into())).unwrap()
            * Expr::rational(1, 10).unwrap();
        let eos = CubicEos::PengRobinson;
        let zero = Expr::integer(0);
        let roots = isolate_compressibility_roots(eos, &zero, &b).unwrap();
        assert_eq!(roots.len(), 3);
        let expected = evaluate_real_algebraic_expression(&(1 + &b)).unwrap();
        let answer =
            select_minimum_gibbs_root(eos, &zero, &b, CompressibilityLimits::default()).unwrap();
        assert!(answer.minimum().root().value().equals(&expected).unwrap());
        assert!(answer.alternatives().is_empty());
    }

    fn assert_is_root(root: &CompressibilityRoot, numerator: i64, denominator: i64) {
        let rational = BigRational::new(numerator.into(), denominator.into());
        assert_eq!(
            root.value()
                .compare_rational_with_limits(&rational, RealAlgebraicLimits::default())
                .unwrap(),
            Ordering::Equal
        );
    }
}
