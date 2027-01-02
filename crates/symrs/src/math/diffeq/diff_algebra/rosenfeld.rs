//! Reusable coherent components for differential radical membership over Q(x).

use super::saturation::saturate;
use super::{DiffAlgebraLimits, DifferentialComponent, DifferentialRing, Result, Work, decompose};
use symrs_algebra::{GroebnerBasis, Polynomial};

/// Intersection of the radical differential ideals of coherent regular systems.
#[derive(Clone, Debug)]
pub struct RosenfeldGroebner {
    ring: DifferentialRing,
    components: Vec<DifferentialComponent>,
    bases: Vec<GroebnerBasis>,
}

/// Build the decomposition and cache the finite algebraic saturation of each component.
pub fn rosenfeld_groebner(
    ring: &DifferentialRing,
    equations: &[Polynomial],
    inequations: &[Polynomial],
    limits: DiffAlgebraLimits,
) -> Result<RosenfeldGroebner> {
    let components = decompose(ring, equations, inequations, limits)?;
    let bases = components
        .iter()
        .map(|component| {
            GroebnerBasis::compute_with_limits(
                component.saturated_basis().iter().cloned(),
                limits.groebner,
            )
        })
        .collect::<std::result::Result<_, _>>()?;
    Ok(RosenfeldGroebner {
        ring: ring.clone(),
        components,
        bases,
    })
}

/// Exact test for membership in the smallest radical differential ideal containing the generators.
pub fn belongs_to_radical_differential_ideal(
    ring: &DifferentialRing,
    generators: &[Polynomial],
    polynomial: &Polynomial,
    limits: DiffAlgebraLimits,
) -> Result<bool> {
    rosenfeld_groebner(ring, generators, &[], limits)?.contains(polynomial, limits)
}

impl RosenfeldGroebner {
    pub fn components(&self) -> &[DifferentialComponent] {
        &self.components
    }

    /// Differential pseudo-normal forms, up to invertible factors. A component
    /// vanishes exactly when its entry is zero. Empty intersection means the unit ideal.
    pub fn normal_forms(
        &self,
        polynomial: &Polynomial,
        limits: DiffAlgebraLimits,
    ) -> Result<Vec<Polynomial>> {
        let mut work = Work::new(limits);
        self.ring.leader_entry(polynomial, Some(&work))?;
        self.components
            .iter()
            .zip(&self.bases)
            .map(|(component, basis)| {
                work.step()?;
                let reduced = component.chain().remainder(polynomial, &mut work)?;
                let remainder = basis.normal_form(&reduced)?;
                if remainder.is_zero() || self.ring.leader(&remainder)?.is_none() {
                    return Ok(remainder);
                }
                // A nonzero rational polynomial remainder may still vanish after extension
                // to Q(x). Test the complementary open locus, eliminating jets before axes.
                if saturate(
                    &self.ring,
                    component.saturated_basis(),
                    std::slice::from_ref(&remainder),
                    &mut work,
                )?
                .is_none()
                {
                    return Ok(Polynomial::zero());
                }
                Ok(remainder)
            })
            .collect()
    }

    /// Whether this polynomial vanishes on every component, including singular branches.
    pub fn contains(&self, polynomial: &Polynomial, limits: DiffAlgebraLimits) -> Result<bool> {
        Ok(self
            .normal_forms(polynomial, limits)?
            .iter()
            .all(Polynomial::is_zero))
    }
}
