#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]

pub mod biophysics;
pub mod epidemiology;
pub mod pharmacology;
pub mod phylogenetics;
pub mod popgen;
pub mod systems;

use num_traits::{One, Signed};
use symrs::math::{
    RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, REAL_ERF_DOMAIN_PREDICATE,
    REAL_POSITIVE_DOMAIN_PREDICATE, is_exact_nonreal_gaussian,
};
use symrs::{DomainCondition, Expr};

/// Admissible scalar parameters shared by stochastic and kinetic models.
#[derive(Clone, Copy)]
pub(crate) enum ScalarDomain {
    Real,
    Positive,
    Nonnegative,
    Frequency,
    InteriorFrequency,
}

impl ScalarDomain {
    pub(crate) fn restrict(self, value: &Expr) -> Option<Expr> {
        if let Some(q) = value.as_rational() {
            let valid = match self {
                Self::Real => true,
                Self::Positive => q.is_positive(),
                Self::Nonnegative => !q.is_negative(),
                Self::Frequency => !q.is_negative() && q <= &One::one(),
                Self::InteriorFrequency => q.is_positive() && q < &One::one(),
            };
            return valid.then(|| value.clone());
        }
        if is_exact_nonreal_gaussian(value) {
            return None;
        }
        let predicate = match self {
            Self::Real => REAL_ERF_DOMAIN_PREDICATE,
            Self::Positive | Self::InteriorFrequency => REAL_POSITIVE_DOMAIN_PREDICATE,
            Self::Nonnegative | Self::Frequency => RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE,
        };
        let bare = value.without_conditions();
        let mut guards = vec![DomainCondition::predicate(predicate, [bare.clone()])];
        if matches!(self, Self::Frequency | Self::InteriorFrequency) {
            guards.push(DomainCondition::predicate(predicate, [1 - bare]));
        }
        Some(value.with_conditions(guards))
    }
}
