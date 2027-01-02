use symrs_algebra::high_precision::DEFAULT_ADAPTIVE_PRECISION_BITS;
use symrs_algebra::linear::normal_forms::NormalFormLimits;

use crate::number_field::{class_group::ClassGroupLimits, units::UnitGroupLimits};

pub(super) const SIGN_GUARD_BITS: u32 = 32;
pub(super) const BITS_PER_DIGIT: u32 = 4;

/// Resource bounds for ray class group and conductor computations.
#[derive(Clone, Copy, Debug)]
pub struct RayClassLimits {
    pub(super) max_classes: usize,
    pub(super) max_generator_prime: u64,
    pub(super) max_modulus_norm: u64,
    pub(super) max_unit_images: usize,
    pub(super) max_sign_digits: u32,
    pub(super) class_group: ClassGroupLimits,
    pub(super) units: UnitGroupLimits,
    pub(super) normal_forms: NormalFormLimits,
}

impl Default for RayClassLimits {
    fn default() -> Self {
        let digits = (DEFAULT_ADAPTIVE_PRECISION_BITS - SIGN_GUARD_BITS) / BITS_PER_DIGIT;
        Self::unbounded().with_max_sign_digits(digits)
    }
}

impl RayClassLimits {
    /// Removes search budgets, including those for real signs and unit images.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_classes: usize::MAX,
            max_generator_prime: u64::MAX,
            max_modulus_norm: u64::MAX,
            max_unit_images: usize::MAX,
            max_sign_digits: u32::MAX,
            class_group: ClassGroupLimits::unbounded(),
            units: UnitGroupLimits::unbounded(),
            normal_forms: NormalFormLimits::unbounded(),
        }
    }

    /// Caps the number of ray ideal classes stored as representatives.
    #[must_use]
    pub const fn with_max_classes(mut self, count: usize) -> Self {
        self.max_classes = count;
        self
    }

    /// Caps the rational primes used to find prime ideal generators.
    #[must_use]
    pub const fn with_max_generator_prime(mut self, prime: u64) -> Self {
        self.max_generator_prime = prime;
        self
    }

    /// Caps the absolute norm of the input finite modulus.
    #[must_use]
    pub const fn with_max_modulus_norm(mut self, norm: u64) -> Self {
        self.max_modulus_norm = norm;
        self
    }

    /// Caps the size of the image of the global units at each modulus.
    #[must_use]
    pub const fn with_max_unit_images(mut self, count: usize) -> Self {
        self.max_unit_images = count;
        self
    }

    /// Caps decimal refinement of real embeddings used to certify signs.
    #[must_use]
    pub const fn with_max_sign_digits(mut self, digits: u32) -> Self {
        self.max_sign_digits = digits;
        self
    }

    /// Sets the limits for the ordinary class group and exact norm searches.
    #[must_use]
    pub const fn with_class_group_limits(mut self, limits: ClassGroupLimits) -> Self {
        self.class_group = limits;
        self
    }

    /// Sets the limits for computing the global units.
    #[must_use]
    pub const fn with_unit_limits(mut self, limits: UnitGroupLimits) -> Self {
        self.units = limits;
        self
    }

    /// Sets the limits for integer Smith reduction of ray relations.
    #[must_use]
    pub const fn with_normal_form_limits(mut self, limits: NormalFormLimits) -> Self {
        self.normal_forms = limits;
        self
    }
}
