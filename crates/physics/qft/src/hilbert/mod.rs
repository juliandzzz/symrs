//! Four-dimensional, gauge-invariant local operators modulo free EOM and IBP.
//!
//! The grading tracks the power of each field separately, including conjugate
//! fields if supplied, and counts covariant derivatives. Lorentz projection is
//! onto the connected group, so parity-odd Lorentz scalars are included.
//! Integration by parts quotients divergences of gauge-invariant currents.
//!
//! For a photon, the three quartic invariants have chiral field contents
//! (4,0), (2,2), and (0,4). The two pure-helicity squares are exchanged by
//! parity; the mixed product is fixed. Thus two combinations are CP even
//! and one is CP odd.

use std::collections::BTreeMap;
use std::num::NonZeroU16;

use num_bigint::BigInt;
use num_traits::Zero;
use rayon::prelude::*;
use thiserror::Error;

mod character;
mod haar;
mod plethysm;

pub mod smeft;
pub mod torus;

/// The two spin factors of the complexified four-dimensional Lorentz group.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum Chirality {
    Left,
    Right,
}

/// A massless free field and its on-shell derivative tower.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum FieldKind {
    Scalar,
    Weyl(Chirality),
    FieldStrength(Chirality),
}

/// An irreducible color representation by its two SU(3) Dynkin labels.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct Su3Rep([u16; 2]);

/// A representation of SU(3) × SU(2) × U(1); unused factors are trivial.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct GaugeRep {
    color: Su3Rep,
    weak_highest_weight: u16,
    abelian_charge: i32,
}

/// One species of identical fields, with a flavor multiplicity.
///
/// Different entries in the input are distinguishable species even when they
/// have equal descriptors. Flavor copies share one field-count variable.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct Field {
    kind: FieldKind,
    gauge: GaugeRep,
    flavors: NonZeroU16,
}

/// A fixed number of copies of each input species and of derivatives.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct OperatorClass {
    field_powers: Vec<u16>,
    derivatives: u16,
}

/// Sparse, field- and derivative-graded Hilbert series.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HilbertSeries {
    max_dimension_twice: u16,
    by_dimension: BTreeMap<u16, BTreeMap<OperatorClass, BigInt>>,
}

/// Invalid input to a Hilbert-series calculation.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum HilbertError {
    #[error("expected {expected} field powers, got {actual}")]
    FieldPowerCount { expected: usize, actual: usize },
}

impl FieldKind {
    /// Twice the engineering dimension of the undifferentiated field.
    pub const fn dimension_twice(self) -> u16 {
        match self {
            Self::Scalar => 2,
            Self::Weyl(_) => 3,
            Self::FieldStrength(_) => 4,
        }
    }

    /// The two highest weights (twice the spins) at a derivative level.
    ///
    /// The free EOM and, for field strengths, the Bianchi identity leave
    /// just the fully symmetrized undotted and dotted spinor indices.
    pub fn lorentz_highest_weights(self, derivatives: u16) -> [u32; 2] {
        let d = u32::from(derivatives);
        match self {
            Self::Scalar => [d, d],
            Self::Weyl(Chirality::Left) => [d + 1, d],
            Self::Weyl(Chirality::Right) => [d, d + 1],
            Self::FieldStrength(Chirality::Left) => [d + 2, d],
            Self::FieldStrength(Chirality::Right) => [d, d + 2],
        }
    }
}

impl Su3Rep {
    pub const fn new(p: u16, q: u16) -> Self {
        Self([p, q])
    }

    pub const fn dynkin_labels(self) -> [u16; 2] {
        self.0
    }
}

impl GaugeRep {
    /// Charges must be integers in a common normalization across fields.
    pub const fn new(color: Su3Rep, weak_highest_weight: u16, abelian_charge: i32) -> Self {
        Self {
            color,
            weak_highest_weight,
            abelian_charge,
        }
    }

    pub const fn color(self) -> Su3Rep {
        self.color
    }

    pub const fn weak_highest_weight(self) -> u16 {
        self.weak_highest_weight
    }

    pub const fn abelian_charge(self) -> i32 {
        self.abelian_charge
    }

    fn is_dual_to(self, other: Self) -> bool {
        let [p, q] = self.color.dynkin_labels();
        other.color == Su3Rep::new(q, p)
            && self.weak_highest_weight == other.weak_highest_weight
            && i64::from(self.abelian_charge) == -i64::from(other.abelian_charge)
    }
}

impl Field {
    pub const fn new(kind: FieldKind, gauge: GaugeRep, flavors: NonZeroU16) -> Self {
        Self {
            kind,
            gauge,
            flavors,
        }
    }

    pub const fn kind(self) -> FieldKind {
        self.kind
    }

    pub const fn gauge(self) -> GaugeRep {
        self.gauge
    }

    pub const fn flavors(self) -> NonZeroU16 {
        self.flavors
    }
}

impl OperatorClass {
    pub fn new(field_powers: Vec<u16>, derivatives: u16) -> Self {
        Self {
            field_powers,
            derivatives,
        }
    }

    pub fn field_powers(&self) -> &[u16] {
        &self.field_powers
    }

    pub const fn derivatives(&self) -> u16 {
        self.derivatives
    }
}

impl HilbertSeries {
    pub const fn max_dimension_twice(&self) -> u16 {
        self.max_dimension_twice
    }

    /// Nonzero coefficients, ordered by twice the dimension, then by class.
    pub fn terms(&self) -> impl Iterator<Item = (u16, &OperatorClass, &BigInt)> {
        self.by_dimension.iter().flat_map(|(&dimension, terms)| {
            terms
                .iter()
                .map(move |(class, count)| (dimension, class, count))
        })
    }

    /// Sum over all field contents and derivative counts at this dimension.
    /// Returns `None` if the dimension is past the truncation.
    pub fn total_at_dimension_twice(&self, dimension_twice: u16) -> Option<BigInt> {
        if dimension_twice > self.max_dimension_twice {
            return None;
        }
        Some(
            self.by_dimension
                .get(&dimension_twice)
                .into_iter()
                .flat_map(BTreeMap::values)
                .sum(),
        )
    }
}

/// Counts a single class without evaluating lower-dimensional classes.
///
/// # Errors
///
/// Returns [`HilbertError::FieldPowerCount`] if the powers do not match the
/// number of input species.
pub fn hilbert_coefficient(
    fields: &[Field],
    field_powers: &[u16],
    derivatives: u16,
) -> Result<BigInt, HilbertError> {
    if fields.len() != field_powers.len() {
        return Err(HilbertError::FieldPowerCount {
            expected: fields.len(),
            actual: field_powers.len(),
        });
    }
    Ok(count_class(
        &occupied_fields(fields, field_powers),
        derivatives,
    ))
}

/// Enumerates all operator classes through the specified doubled dimension.
pub fn hilbert_series(fields: &[Field], max_dimension_twice: u16) -> HilbertSeries {
    const PARALLEL_CLASSES: usize = 64;
    let mut classes = Vec::new();
    enumerate_classes(
        fields,
        max_dimension_twice,
        &mut Vec::with_capacity(fields.len()),
        0,
        &mut classes,
    );
    let count = |(dimension, class): (u16, OperatorClass)| {
        let coefficient = count_class(
            &occupied_fields(fields, class.field_powers()),
            class.derivatives(),
        );
        (!coefficient.is_zero()).then_some((dimension, class, coefficient))
    };
    let nonzero: Vec<_> = if classes.len() >= PARALLEL_CLASSES {
        classes.into_par_iter().filter_map(count).collect()
    } else {
        classes.into_iter().filter_map(count).collect()
    };
    let mut by_dimension = BTreeMap::<_, BTreeMap<_, _>>::new();
    for (dimension, class, count) in nonzero {
        by_dimension
            .entry(dimension)
            .or_default()
            .insert(class, count);
    }
    HilbertSeries {
        max_dimension_twice,
        by_dimension,
    }
}

fn count_class(occupied: &[(Field, u16)], derivatives: u16) -> BigInt {
    if !admissible_centers(occupied, derivatives) {
        return BigInt::ZERO;
    }
    let count = plethysm::ibp_euler_coefficient(occupied, derivatives)
        + conformal_correction(occupied, derivatives);
    debug_assert!(count.sign() != num_bigint::Sign::Minus);
    count
}

fn occupied_fields(fields: &[Field], powers: &[u16]) -> Vec<(Field, u16)> {
    fields
        .iter()
        .copied()
        .zip(powers.iter().copied())
        .filter(|&(_, power)| power != 0)
        .collect()
}

fn enumerate_classes(
    fields: &[Field],
    dimension_left: u16,
    powers: &mut Vec<u16>,
    base_dimension: u16,
    classes: &mut Vec<(u16, OperatorClass)>,
) {
    let Some((field, rest)) = fields.split_first() else {
        for derivatives in 0..=dimension_left / 2 {
            classes.push((
                base_dimension + 2 * derivatives,
                OperatorClass::new(powers.clone(), derivatives),
            ));
        }
        return;
    };
    let dimension = field.kind().dimension_twice();
    for power in 0..=dimension_left / dimension {
        powers.push(power);
        let spent = power * dimension;
        enumerate_classes(
            rest,
            dimension_left - spent,
            powers,
            base_dimension + spent,
            classes,
        );
        powers.pop();
    }
}

fn admissible_centers(occupied: &[(Field, u16)], derivatives: u16) -> bool {
    let mut charge = 0i128;
    let mut triality = 0u32;
    let mut weak = 0u16;
    let mut left = u32::from(derivatives % 2);
    let mut right = left;
    for &(field, power) in occupied {
        let gauge = field.gauge();
        let [p, q] = gauge.color().dynkin_labels();
        let [l, r] = field.kind().lorentz_highest_weights(0);
        charge += i128::from(gauge.abelian_charge()) * i128::from(power);
        triality = (triality + (u32::from(p) + 2 * u32::from(q)) * u32::from(power % 3)) % 3;
        weak ^= (gauge.weak_highest_weight() & power) & 1;
        left ^= (l & u32::from(power)) & 1;
        right ^= (r & u32::from(power)) & 1;
    }
    charge == 0 && triality == 0 && weak == 0 && left == 0 && right == 0
}

fn conformal_correction(occupied: &[(Field, u16)], derivatives: u16) -> BigInt {
    // The exterior-translation Euler characteristic counts null scalars with
    // a sign. Only the vacuum, singleton modules and twist-two vector currents
    // can supply such scalars in the free-field polynomial algebra.
    match (occupied, derivatives) {
        ([], 4) => BigInt::from(-1),
        ([(field, 1)], 2) if field.gauge() == GaugeRep::default() => {
            let flavors = BigInt::from(field.flavors().get());
            match field.kind() {
                FieldKind::Scalar => flavors,
                FieldKind::FieldStrength(_) => -flavors,
                FieldKind::Weyl(_) => BigInt::ZERO,
            }
        }
        ([(field, 2)], 2)
            if field.kind() == FieldKind::Scalar && field.gauge().is_dual_to(field.gauge()) =>
        {
            let flavors = BigInt::from(field.flavors().get());
            // The identical-scalar derivative current is antisymmetric in its
            // two multiplet slots. The SU(3) self-dual form is symmetric; the
            // SU(2) form has sign (-1)^(highest weight).
            if field.gauge().weak_highest_weight() % 2 == 0 {
                &flavors * (&flavors - 1) / 2
            } else {
                &flavors * (&flavors + 1) / 2
            }
        }
        ([(a, 1), (b, 1)], d) if a.gauge().is_dual_to(b.gauge()) => {
            use Chirality::{Left, Right};
            use FieldKind::{Scalar, Weyl};
            match (a.kind(), b.kind(), d) {
                (Scalar, Scalar, 2)
                | (Weyl(Left), Weyl(Right), 1)
                | (Weyl(Right), Weyl(Left), 1) => {
                    BigInt::from(a.flavors().get()) * BigInt::from(b.flavors().get())
                }
                _ => BigInt::ZERO,
            }
        }
        _ => BigInt::ZERO,
    }
}

#[cfg(test)]
mod tests;
