//! Four-dimensional gauge-invariant operators and five-dimensional vacuum gravity modulo free EOM and IBP.
//!
//! The grading tracks the power of each field separately, including conjugate
//! fields if supplied, and counts covariant derivatives. Lorentz projection is
//! onto the connected group, so parity-odd Lorentz scalars are included.
//! Integration by parts quotients divergences of invariant currents. A
//! [`FieldKind::ShiftSymmetricScalar`] has no undifferentiated mode in either
//! operators or currents: its first derivative costs one derivative as usual.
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
use symrs_core::{ActiveCancellation, check_cancelled};
use thiserror::Error;

mod character;
mod gravity;
mod haar;
mod parity;
mod plethysm;

pub mod smeft;
pub mod torus;

pub use gravity::vacuum_gravity_5d;
pub use parity::{
    Parity, ParityHilbertSeries, hilbert_parity_coefficient,
    hilbert_parity_coefficient_with_scalar_parities, hilbert_series_parity,
    hilbert_series_parity_with_scalar_parities,
};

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
    /// A dimension-one scalar with only the symmetric traceless jets ∂ⁿφ, n ≥ 1.
    ShiftSymmetricScalar,
    Weyl(Chirality),
    FieldStrength(Chirality),
    /// Chiral spin-3/2 Rarita–Schwinger curvature of dimension 5/2.
    GravitinoCurvature(Chirality),
    /// Chiral spin-two Weyl tensor, of curvature dimension two.
    WeylCurvature(Chirality),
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

/// Invalid input or an interrupted Hilbert-series calculation.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum HilbertError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("could not reserve Hilbert-series workspace: {0}")]
    Allocation(#[from] std::collections::TryReserveError),
    #[error("expected {expected} field powers, got {actual}")]
    FieldPowerCount { expected: usize, actual: usize },
    #[error("5D vacuum gravity series supports mass dimensions up to {maximum}")]
    GravityDimensionLimit { maximum: u16 },
    #[error("chiral field at index {index} has no matching parity-conjugate partner")]
    UnpairedChiralField { index: usize },
    #[error("expected {expected} scalar parities, got {actual}")]
    ScalarParityCount { expected: usize, actual: usize },
    #[error(transparent)]
    Character(#[from] symrs::lie::LieError),
}

/// Connected SO(4) projection or the trace on the reflected O(4) component.
#[derive(Clone, Copy, Eq, PartialEq)]
enum Component {
    Connected,
    Reflected,
}

impl Component {
    // A reflected chiral cycle alternates between helicities, so a cycle
    // of r pairs costs 2r jet levels and acts by ψ₂ᵣ on the gauge character.
    fn stride(self, kind: FieldKind) -> u16 {
        if self == Self::Reflected && kind.chiral().is_some() {
            2
        } else {
            1
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct ChiralField {
    chirality: Chirality,
    twice_spin: u32,
    dimension_twice: u16,
    parity_partner: FieldKind,
}

impl FieldKind {
    /// One helicity of the massless gravitino curvature. Supply both helicities
    /// to [`hilbert_series_parity`] for a Majorana gravitino.
    ///
    /// # Examples
    ///
    /// ```
    /// use symrs_qft::hilbert::{Chirality, FieldKind};
    /// let psi = FieldKind::gravitino_curvature(Chirality::Left);
    /// assert_eq!(psi.lorentz_highest_weights(2), [5, 2]);
    /// ```
    #[must_use]
    pub const fn gravitino_curvature(chirality: Chirality) -> Self {
        Self::GravitinoCurvature(chirality)
    }

    /// Twice the engineering dimension of the undifferentiated field.
    pub const fn dimension_twice(self) -> u16 {
        match self.chiral() {
            None => 2,
            Some(field) => field.dimension_twice,
        }
    }

    /// The two highest weights (twice the spins) at a derivative level.
    ///
    /// The free EOM and the field-strength and curvature Bianchi identities leave
    /// just the fully symmetrized undotted and dotted spinor indices. Level zero
    /// describes the underlying field even if the shift removes it from the tower.
    pub fn lorentz_highest_weights(self, derivatives: u16) -> [u32; 2] {
        let d = u32::from(derivatives);
        let Some(field) = self.chiral() else {
            return [d, d];
        };
        match field.chirality {
            Chirality::Left => [d + field.twice_spin, d],
            Chirality::Right => [d, d + field.twice_spin],
        }
    }

    const fn minimum_derivatives(self) -> u16 {
        match self {
            Self::ShiftSymmetricScalar => 1,
            _ => 0,
        }
    }

    fn is_fermion(self) -> bool {
        self.chiral()
            .is_some_and(|field| !field.twice_spin.is_multiple_of(2))
    }

    const fn chiral(self) -> Option<ChiralField> {
        // Flip only the chirality in a copy so reflection preserves the species.
        let mut parity_partner = self;
        let (side, twice_spin, dimension_twice) = match &mut parity_partner {
            Self::Scalar | Self::ShiftSymmetricScalar => return None,
            Self::Weyl(side) => (side, 1, 3),
            Self::FieldStrength(side) => (side, 2, 4),
            Self::GravitinoCurvature(side) => (side, 3, 5),
            Self::WeylCurvature(side) => (side, 4, 4),
        };
        let chirality = *side;
        *side = match chirality {
            Chirality::Left => Chirality::Right,
            Chirality::Right => Chirality::Left,
        };
        Some(ChiralField {
            chirality,
            twice_spin,
            dimension_twice,
            parity_partner,
        })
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
    fn from_terms(
        max_dimension_twice: u16,
        terms: impl IntoIterator<Item = (u16, OperatorClass, BigInt)>,
    ) -> Self {
        let mut by_dimension = BTreeMap::<_, BTreeMap<_, _>>::new();
        for (dimension, class, count) in terms {
            by_dimension
                .entry(dimension)
                .or_default()
                .insert(class, count);
        }
        Self {
            max_dimension_twice,
            by_dimension,
        }
    }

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
/// number of input species, or an error on cancellation or workspace exhaustion.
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
    count_class(fields, field_powers, derivatives, Component::Connected)
}

/// Enumerates all operator classes through the specified doubled dimension.
///
/// # Errors
/// Returns an error if cancelled or if the enumeration cannot reserve workspace.
pub fn hilbert_series(
    fields: &[Field],
    max_dimension_twice: u16,
) -> Result<HilbertSeries, HilbertError> {
    let terms = project_classes(fields, max_dimension_twice, |dimension, class| {
        let coefficient = count_class(
            fields,
            class.field_powers(),
            class.derivatives(),
            Component::Connected,
        )?;
        Ok((!coefficient.is_zero()).then_some((dimension, class, coefficient)))
    })?;
    Ok(HilbertSeries::from_terms(max_dimension_twice, terms))
}

fn count_class(
    fields: &[Field],
    powers: &[u16],
    derivatives: u16,
    component: Component,
) -> Result<BigInt, HilbertError> {
    check_cancelled()?;
    let mut occupied = Vec::new();
    let mut extra = derivatives;
    let mut field_count = 0_u128;
    for (&field, &power) in fields.iter().zip(powers) {
        check_cancelled()?;
        if power == 0 {
            continue;
        }
        let Some(left) = extra.checked_sub(power * field.kind().minimum_derivatives()) else {
            return Ok(BigInt::ZERO);
        };
        extra = left;
        field_count += u128::from(power);
        occupied.try_reserve(1)?;
        occupied.push((field, power));
    }
    let shifted = derivatives - extra;
    if ibp_forces_zero(field_count, shifted, derivatives)
        || !admissible_centers(&occupied, derivatives)
    {
        return Ok(BigInt::ZERO);
    }
    if component == Component::Reflected {
        // One representative of each matched pair generates even cycles only.
        occupied.retain(|(field, _)| {
            field
                .kind()
                .chiral()
                .is_none_or(|chiral| chiral.chirality == Chirality::Left)
        });
    }
    let count = plethysm::ibp_euler_coefficient(&occupied, extra, component)?;
    debug_assert!(component == Component::Reflected || count.sign() != num_bigint::Sign::Minus);
    Ok(count)
}

// Resolve the exceptional cohomology sectors before taking the Euler characteristic.
// With at most two fields IBP moves every free derivative to one leg. Its traceless
// jet cannot pair with the other leg, except for two mandatory gradients (kinetic).
// This also removes the spurious vacuum, EOM, conserved-current and dφ ∧ F terms.
fn ibp_forces_zero(fields: u128, shifted: u16, derivatives: u16) -> bool {
    if fields <= 2 {
        return derivatives != 0 && !(shifted == 2 && derivatives == 2);
    }
    // The remaining closed three-form dφ₁ ∧ dφ₂ ∧ dφ₃ is not an operator.
    // Every cubic gradient scalar contains two distinct dot products A,B of
    // the three null momenta. IBP gives AB + BC = 0 and its cyclic permutations,
    // with all legs still differentiated in each current. Hence AB = 0.
    fields == 3 && shifted == 3
}

// Enumerate field powers as a mixed-radix counter. Reserve each mandatory
// gradient up front; only the excess derivatives can enter the IBP complex.
fn project_classes<T: Send>(
    fields: &[Field],
    max_dimension_twice: u16,
    project: impl Fn(u16, OperatorClass) -> Result<Option<T>, HilbertError> + Sync,
) -> Result<Vec<T>, HilbertError> {
    const PARALLEL_CLASSES: usize = 64;
    const BATCH_SIZE: usize = 1024;
    let active = ActiveCancellation::snapshot();
    active.check()?;
    let mut terms = Vec::new();
    let mut flush = |batch: &mut Vec<(u16, OperatorClass)>| -> Result<(), HilbertError> {
        let results: Vec<_> = if batch.len() >= PARALLEL_CLASSES {
            batch
                .par_drain(..)
                .filter_map(|(dimension, class)| {
                    active.enter(|| project(dimension, class)).transpose()
                })
                .collect::<Result<_, _>>()?
        } else {
            batch
                .drain(..)
                .filter_map(|(dimension, class)| project(dimension, class).transpose())
                .collect::<Result<_, _>>()?
        };
        terms.try_reserve(results.len())?;
        terms.extend(results);
        Ok(())
    };
    let mut batch = Vec::new();
    let mut powers = Vec::new();
    powers.try_reserve_exact(fields.len())?;
    powers.resize(fields.len(), 0_u16);
    let mut remaining = max_dimension_twice;
    let mut required = 0_u16;
    loop {
        for extra in 0..=remaining / 2 {
            check_cancelled()?;
            let dimension = max_dimension_twice - remaining + 2 * extra;
            batch.try_reserve(1)?;
            batch.push((
                dimension,
                OperatorClass::new(powers.clone(), required + extra),
            ));
            if batch.len() == BATCH_SIZE {
                flush(&mut batch)?;
            }
        }
        let mut slots = fields.iter().zip(&mut powers).rev();
        loop {
            let Some((field, power)) = slots.next() else {
                flush(&mut batch)?;
                return Ok(terms);
            };
            let minimum = field.kind().minimum_derivatives();
            let cost = field.kind().dimension_twice() + 2 * minimum;
            if remaining >= cost {
                remaining -= cost;
                required += minimum;
                *power += 1;
                break;
            }
            remaining += *power * cost;
            required -= *power * minimum;
            *power = 0;
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use character::{su2_character, su2_singlet, su3_character, su3_singlet};

    fn euler(occupied: &[(Field, u16)], extra: u16) -> BigInt {
        plethysm::ibp_euler_coefficient(occupied, extra, Component::Connected).unwrap()
    }

    #[test]
    fn weyl_constant_terms_normalize_haar() {
        let doublet = su2_character(1);
        assert_eq!(su2_singlet(&doublet), BigInt::ZERO);
        assert_eq!(su2_singlet(&doublet.multiply(&doublet)), 1.into());
        assert_eq!(su2_singlet(&doublet.map_exponents(|w| w * 2)), (-1).into());

        let triplet = su3_character(Su3Rep::new(1, 0));
        let antitriplet = su3_character(Su3Rep::new(0, 1));
        let adjoint = su3_character(Su3Rep::new(1, 1));
        assert_eq!(su3_singlet(&triplet), BigInt::ZERO);
        assert_eq!(su3_singlet(&triplet.multiply(&antitriplet)), 1.into());
        assert_eq!(
            su3_singlet(&triplet.multiply(&triplet).multiply(&triplet)),
            1.into()
        );
        assert_eq!(
            su3_singlet(&adjoint.multiply(&adjoint).multiply(&adjoint)),
            2.into()
        );
        assert_eq!(su3_singlet(&triplet.map_exponents(|w| w * 3)), 1.into());
        let sextet = su3_character(Su3Rep::new(2, 0));
        let antisextet = su3_character(Su3Rep::new(0, 2));
        assert_eq!(su3_singlet(&sextet.multiply(&antisextet)), 1.into());
        assert_eq!(su3_singlet(&sextet.multiply(&antitriplet)), BigInt::ZERO);
    }

    #[test]
    fn singleton_jet_weights_are_eom_shortened() {
        use Chirality::{Left, Right};
        assert_eq!(FieldKind::Scalar.lorentz_highest_weights(2), [2, 2]);
        assert_eq!(FieldKind::Weyl(Left).lorentz_highest_weights(2), [3, 2]);
        assert_eq!(FieldKind::Weyl(Right).lorentz_highest_weights(2), [2, 3]);
        assert_eq!(
            FieldKind::FieldStrength(Left).lorentz_highest_weights(2),
            [4, 2]
        );
        assert_eq!(
            FieldKind::FieldStrength(Right).lorentz_highest_weights(2),
            [2, 4]
        );
    }

    #[test]
    fn real_scalar_hilbert_series_through_dimension_eight() {
        let scalar = field(FieldKind::Scalar, GaugeRep::default(), 1);
        assert_eq!(count(&[scalar], &[4], 0), 1.into());
        assert_eq!(count(&[scalar], &[6], 0), 1.into());
        assert_eq!(count(&[scalar], &[4], 2), BigInt::ZERO);
        let series = hilbert_series(&[scalar], 16).unwrap();
        assert_eq!(series.max_dimension_twice(), 16);
        for dimension in 0..8 {
            assert_eq!(
                series.total_at_dimension_twice(2 * dimension),
                Some(1.into())
            );
            assert_eq!(
                series.total_at_dimension_twice(2 * dimension + 1),
                Some(BigInt::ZERO)
            );
        }
        assert_eq!(series.total_at_dimension_twice(16), Some(2.into()));
        assert_eq!(series.total_at_dimension_twice(17), None);
        // The second dimension-eight operator is the four-point contact term
        // proportional to the unique symmetric quadratic in s,t,u with s+t+u=0.
        assert!(series.terms().any(|(d, class, count)| d == 16
            && class.field_powers() == [4]
            && class.derivatives() == 4
            && *count == 1.into()));
        for (dimension, class, count) in series.terms() {
            assert_eq!(
                dimension,
                2 * (class.field_powers()[0] + class.derivatives())
            );
            assert_eq!(
                Ok(count.clone()),
                hilbert_coefficient(&[scalar], class.field_powers(), class.derivatives())
            );
        }
        assert_eq!(
            hilbert_coefficient(&[scalar], &[], 0),
            Err(HilbertError::FieldPowerCount {
                expected: 1,
                actual: 0
            })
        );
    }

    #[test]
    fn shift_symmetric_scalar_series_and_axion_parity_through_dimension_thirteen() {
        let fields = [field(
            FieldKind::ShiftSymmetricScalar,
            GaugeRep::default(),
            1,
        )];
        let series = hilbert_series(&fields, 26).unwrap();
        let terms: Vec<_> = series
            .terms()
            .map(|(d, class, count)| {
                (
                    d,
                    class.field_powers()[0],
                    class.derivatives(),
                    count.clone(),
                )
            })
            .collect();
        // Besides the identity and kinetic term: four-point s²+t²+u², stu,
        // (s²+t²+u²)², the six-gradient contact and a five-point Gram determinant.
        assert_eq!(
            terms,
            [
                (0, 0, 0, 1.into()),
                (8, 2, 2, 1.into()),
                (16, 4, 4, 1.into()),
                (20, 4, 6, 1.into()),
                (24, 4, 8, 1.into()),
                (24, 6, 6, 1.into()),
                (26, 5, 8, 1.into()),
            ]
        );
        let dilaton = hilbert_series_parity(&fields, 26).unwrap();
        let axion =
            hilbert_series_parity_with_scalar_parities(&fields, &[Parity::Odd], 26).unwrap();
        assert_eq!(dilaton.total(), &series);
        assert_eq!(dilaton.even(), &series);
        assert_eq!(axion.total(), &series);
        assert_eq!(axion.odd().terms().count(), 1);
        assert_eq!(
            axion.total_at_dimension_twice(26),
            Some((0.into(), 1.into()))
        );
        for (d, n, derivatives, expected) in terms {
            assert_eq!(count(&fields, &[n], derivatives), expected);
            assert_eq!(
                hilbert_parity_coefficient(&fields, &[n], derivatives).unwrap(),
                (expected, 0.into())
            );
            let split = hilbert_parity_coefficient_with_scalar_parities(
                &fields,
                &[Parity::Odd],
                &[n],
                derivatives,
            )
            .unwrap();
            assert_eq!(
                split,
                if d == 26 {
                    (0.into(), 1.into())
                } else {
                    (1.into(), 0.into())
                }
            );
        }
    }

    #[test]
    fn shifted_forms_keep_kinetic_and_top_forms_but_not_null_currents() {
        let shifted = field(FieldKind::ShiftSymmetricScalar, GaugeRep::default(), 4);
        // At total derivative degree four the closed one-, two- and three-forms
        // enter the raw Euler sum as −V, ∧²V and −∧³V, not as operators.
        assert_eq!(euler(&[(shifted, 1)], 3), (-4).into());
        assert_eq!(euler(&[(shifted, 2)], 2), 6.into());
        assert_eq!(euler(&[(shifted, 3)], 1), (-4).into());
        for (n, d) in [
            (1, 0),
            (1, 2),
            (1, 4),
            (2, 0),
            (2, 4),
            (3, 4),
            (4, 2),
            (u16::MAX, 4),
        ] {
            assert_eq!(count(&[shifted], &[n], d), BigInt::ZERO);
        }
        assert_eq!(count(&[shifted], &[2], 2), 10.into());
        // Sym²(Sym² V) gives 55 metric contractions, ∧⁴ V one epsilon.
        assert_eq!(
            hilbert_parity_coefficient(&[shifted], &[4], 4).unwrap(),
            (55.into(), 1.into())
        );
        let single = field(FieldKind::ShiftSymmetricScalar, GaugeRep::default(), 1);
        let ordinary = field(FieldKind::Scalar, GaugeRep::default(), 1);
        assert_eq!(count(&[single, ordinary], &[1, 1], 2), BigInt::ZERO);
        assert_eq!(count(&[single, single], &[1, 1], 2), 1.into());
        assert_eq!(
            hilbert_parity_coefficient_with_scalar_parities(
                &[ordinary, single, ordinary],
                &[Parity::Even, Parity::Odd, Parity::Even],
                &[1, 1, 1],
                2,
            )
            .unwrap(),
            (0.into(), 1.into())
        );
        assert_eq!(
            hilbert_series_parity_with_scalar_parities(&[ordinary, single], &[Parity::Odd], 8),
            Err(HilbertError::ScalarParityCount {
                expected: 2,
                actual: 1
            })
        );
    }

    #[test]
    fn shifted_maxwell_counts_only_derivative_couplings() {
        let neutral = GaugeRep::default();
        let fields = [
            field(FieldKind::ShiftSymmetricScalar, neutral, 1),
            field(FieldKind::FieldStrength(Chirality::Left), neutral, 1),
            field(FieldKind::FieldStrength(Chirality::Right), neutral, 1),
        ];
        assert_eq!(count(&fields, &[1, 2, 0], 0), BigInt::ZERO);
        assert_eq!(count(&fields, &[1, 1, 0], 2), BigInt::ZERO);
        assert_eq!(
            hilbert_parity_coefficient(&fields, &[2, 1, 1], 2).unwrap(),
            (1.into(), 0.into())
        );
        assert_eq!(
            hilbert_parity_coefficient(&fields, &[2, 2, 0], 2).unwrap(),
            (1.into(), 1.into())
        );
        let paired = hilbert_series_parity(&fields, 16).unwrap();
        assert_eq!(paired.total(), &hilbert_series(&fields, 16).unwrap());
    }

    #[test]
    fn series_and_coefficient_propagate_cancellation_before_exhaustive_search() {
        let fields = [field(
            FieldKind::ShiftSymmetricScalar,
            GaugeRep::default(),
            1,
        )];
        let token = symrs_core::CancellationToken::new();
        token.cancel();
        symrs_core::with_cancellation(&token, || {
            assert!(matches!(
                hilbert_series(&fields, u16::MAX),
                Err(HilbertError::Cancelled(_))
            ));
            assert!(matches!(
                hilbert_series_parity(&fields, u16::MAX),
                Err(HilbertError::Cancelled(_))
            ));
            assert!(matches!(
                hilbert_coefficient(&fields, &[4], 4),
                Err(HilbertError::Cancelled(_))
            ));
            assert!(matches!(
                hilbert_parity_coefficient(&fields, &[4], 4),
                Err(HilbertError::Cancelled(_))
            ));
        });
    }

    #[test]
    fn ibp_removes_spurious_vacuum_and_singleton_terms() {
        let scalar = field(FieldKind::Scalar, GaugeRep::default(), 1);
        let photon = field(
            FieldKind::FieldStrength(Chirality::Left),
            GaugeRep::default(),
            1,
        );
        assert_eq!(euler(&[], 4), 1.into());
        assert_eq!(euler(&[(scalar, 1)], 2), (-1).into());
        assert_eq!(euler(&[(photon, 1)], 2), 1.into());
        assert_eq!(count(&[], &[], 4), BigInt::ZERO);
        assert_eq!(count(&[scalar], &[1], 2), BigInt::ZERO);
        assert_eq!(count(&[photon], &[1], 2), BigInt::ZERO);
    }

    #[test]
    fn conserved_bilinear_currents_have_no_scalar_descendants() {
        let real_pair = field(FieldKind::Scalar, GaugeRep::default(), 2);
        let pseudoreal = field(FieldKind::Scalar, GaugeRep::new(Su3Rep::default(), 1, 0), 1);
        for scalar in [real_pair, pseudoreal] {
            assert_eq!(euler(&[(scalar, 2)], 2), (-1).into());
            assert_eq!(count(&[scalar], &[2], 2), BigInt::ZERO);
        }

        let charge = |q| GaugeRep::new(Su3Rep::default(), 0, q);
        let fields = [
            field(FieldKind::Scalar, charge(1), 2),
            field(FieldKind::Scalar, charge(-1), 3),
        ];
        assert_eq!(euler(&[(fields[0], 1), (fields[1], 1)], 2), (-6).into());
        assert_eq!(count(&fields, &[1, 1], 0), 6.into());
        assert_eq!(count(&fields, &[1, 1], 2), BigInt::ZERO);
        assert_eq!(count(&fields, &[3, 1], 0), BigInt::ZERO);

        let left = field(FieldKind::Weyl(Chirality::Left), charge(1), 1);
        let right = field(FieldKind::Weyl(Chirality::Right), charge(-1), 1);
        assert_eq!(euler(&[(left, 1), (right, 1)], 1), (-1).into());
        assert_eq!(count(&[left, right], &[1, 1], 1), BigInt::ZERO);
    }

    #[test]
    fn symmetric_and_exterior_plethysms_respect_statistics() {
        let weak_doublet = GaugeRep::new(Su3Rep::default(), 1, 0);
        assert_eq!(
            count(&[field(FieldKind::Scalar, weak_doublet, 1)], &[2], 0),
            BigInt::ZERO
        );
        assert_eq!(
            count(&[field(FieldKind::Scalar, weak_doublet, 2)], &[2], 0),
            1.into()
        );
        let triplet = field(FieldKind::Scalar, GaugeRep::new(Su3Rep::new(1, 0), 0, 0), 1);
        assert_eq!(count(&[triplet], &[3], 0), BigInt::ZERO);
        assert_eq!(count(&[triplet; 3], &[1, 1, 1], 0), 1.into());

        let kind = FieldKind::Weyl(Chirality::Left);
        let fermion = field(kind, GaugeRep::default(), 1);
        assert_eq!(count(&[fermion], &[2], 0), 1.into());
        assert_eq!(count(&[fermion], &[4], 0), BigInt::ZERO);
        assert_eq!(
            count(&[field(kind, GaugeRep::default(), 2)], &[4], 0),
            1.into()
        );
    }

    #[test]
    fn photon_quartic_connected_lorentz_includes_one_cp_odd_invariant() {
        let photon = [Chirality::Left, Chirality::Right]
            .map(|chirality| field(FieldKind::FieldStrength(chirality), GaugeRep::default(), 1));
        assert_eq!(count(&photon, &[2, 0], 0), 1.into());
        assert_eq!(count(&photon, &[0, 2], 0), 1.into());
        assert_eq!(count(&photon, &[1, 1], 0), BigInt::ZERO);
        for left in 0..=3 {
            assert_eq!(count(&photon, &[left, 3 - left], 0), BigInt::ZERO);
        }
        let sectors: Vec<_> = (0..=4)
            .map(|left| count(&photon, &[left, 4 - left], 0))
            .collect();
        assert_eq!(sectors, [1, 0, 1, 0, 1].map(BigInt::from));
        // Charge conjugation contributes (-1)^4. Parity swaps the two pure
        // helicity squares and fixes the product of the quadratic invariants.
        let total: BigInt = sectors.iter().sum();
        let cp_trace = &sectors[2];
        assert_eq!((&total + cp_trace) / 2, 2.into());
        assert_eq!((&total - cp_trace) / 2, 1.into());
    }

    #[test]
    fn vacuum_weyl_curvature_has_two_helicities_and_bosonic_jets() {
        let [left, right] = [Chirality::Left, Chirality::Right].map(FieldKind::WeylCurvature);
        assert_eq!(left.dimension_twice(), 4);
        assert_eq!(left.lorentz_highest_weights(0), [4, 0]);
        assert_eq!(right.lorentz_highest_weights(0), [0, 4]);
        assert_eq!(left.lorentz_highest_weights(2), [6, 2]);
        assert_eq!(right.lorentz_highest_weights(2), [2, 6]);

        let fields = [left, right].map(|kind| field(kind, GaugeRep::default(), 1));
        let series = hilbert_series(&fields, 20).unwrap();
        for (dimension, total) in [(4, 2), (6, 2), (8, 3), (10, 7)] {
            assert_eq!(
                series.total_at_dimension_twice(2 * dimension),
                Some(total.into())
            );
        }
        assert_eq!(count(&fields, &[2, 1], 2), BigInt::ZERO);
        assert_eq!(count(&fields, &[3, 0], 4), BigInt::ZERO);
        assert_eq!(count(&fields, &[2, 2], 2), 1.into());
    }

    #[test]
    fn gravitino_curvature_has_shortened_jets_and_exterior_powers() {
        let [left, right] = [Chirality::Left, Chirality::Right].map(FieldKind::gravitino_curvature);
        assert_eq!(left.dimension_twice(), 5);
        assert_eq!(left.lorentz_highest_weights(0), [3, 0]);
        assert_eq!(right.lorentz_highest_weights(0), [0, 3]);
        assert_eq!(left.lorentz_highest_weights(2), [5, 2]);
        assert_eq!(right.lorentz_highest_weights(2), [2, 5]);

        let psi = field(left, GaugeRep::default(), 1);
        assert_eq!(count(&[psi], &[2], 0), 1.into());
        assert_eq!(count(&[psi], &[4], 0), 1.into());
        assert_eq!(count(&[psi], &[6], 0), BigInt::ZERO);
    }

    #[test]
    fn parallel_series_keeps_exact_order_and_coefficients() {
        let scalar = field(FieldKind::Scalar, GaugeRep::default(), 1);
        let fields = [scalar, scalar];
        let series = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("test thread pool")
                .install(|| hilbert_series(&fields, 16).unwrap())
        };
        assert_eq!(series(1), series(3));
    }

    #[test]
    fn rational_laurent_arithmetic_has_unbounded_signed_exponents() {
        use num_rational::BigRational;
        use torus::LaurentPolynomial;

        let huge = BigInt::from(1) << 96usize;
        let half = BigRational::new(1.into(), 2.into());
        let third = BigRational::new(1.into(), 3.into());
        let p: LaurentPolynomial<1> = [([huge.clone()], half.clone()), ([0.into()], third.clone())]
            .into_iter()
            .collect();
        let q = LaurentPolynomial::monomial([-&huge], third.clone());
        let product = p.multiply(&q);
        assert_eq!(product.coefficient(&[0.into()]), Some(&(&half * &third)));
        assert_eq!(product.coefficient(&[-&huge]), Some(&(&third * &third)));
        let mut cancelled = product.clone();
        cancelled.add_scaled(&product, &BigRational::from_integer((-1).into()));
        assert_eq!(cancelled, LaurentPolynomial::default());

        let power = -(&huge * 2u8);
        let adams = p.adams(&power);
        assert_eq!(adams.coefficient(&[&huge * &power]), Some(&half));
        assert_eq!(adams.coefficient(&[0.into()]), Some(&third));
        let at_identity = p.adams(&BigInt::ZERO);
        assert_eq!(
            at_identity,
            LaurentPolynomial::monomial([0.into()], half + third)
        );
        assert_eq!(
            q.normalized_haar(&[torus::WeylFactor::Su2]),
            Ok(BigRational::ZERO)
        );
        assert_eq!(
            torus::u1_character(i64::MIN).normalized_haar(&[torus::WeylFactor::Su2]),
            Ok(BigRational::ZERO)
        );
    }

    #[test]
    fn normalized_haar_projects_nonclass_monomials_with_full_weyl_density() {
        use num_rational::BigRational;
        use torus::{LaurentPolynomial, WeylFactor::*};

        let one = BigRational::from_integer(1.into());
        let monomial = |weight| LaurentPolynomial::monomial([BigInt::from(weight)], one.clone());
        assert_eq!(monomial(0).normalized_haar(&[Su2]), Ok(one.clone()));
        assert_eq!(monomial(0).normalized_haar(&[U1]), Ok(one.clone()));
        assert_eq!(monomial(2).normalized_haar(&[U1]), Ok(BigRational::ZERO));
        let su2_root = BigRational::new((-1).into(), 2.into());
        assert_eq!(monomial(2).normalized_haar(&[Su2]), Ok(su2_root.clone()));
        assert_eq!(monomial(-2).normalized_haar(&[Su2]), Ok(su2_root));
        let su3_root = LaurentPolynomial::monomial([1.into(), (-1).into()], one.clone());
        assert_eq!(
            su3_root.normalized_haar(&[Su3]),
            Ok(BigRational::new((-1).into(), 3.into()))
        );
        let spin4_root_product = LaurentPolynomial::monomial([2.into(), (-2).into()], one.clone());
        assert_eq!(
            spin4_root_product.normalized_haar(&[Spin4]),
            Ok(BigRational::new(1.into(), 4.into()))
        );
        assert_eq!(
            spin4_root_product.normalized_haar(&[Su2, Su2]),
            spin4_root_product.normalized_haar(&[Spin4])
        );

        let weight = [0, 2, 1, -1, 2, -2].map(BigInt::from);
        let product = LaurentPolynomial::monomial(weight, one.clone());
        assert_eq!(
            product.normalized_haar(&[U1, Su2, Su3, Spin4]),
            Ok(BigRational::new(1.into(), 24.into()))
        );
        assert_eq!(LaurentPolynomial::<0>::one().normalized_haar(&[]), Ok(one));
    }

    #[test]
    fn rational_characters_preserve_gauge_and_lorentz_singlets() {
        use num_rational::BigRational;
        use torus::{TorusError, WeylFactor::*};

        let triplet = torus::su3_character(Su3Rep::new(1, 0));
        let antitriplet = torus::su3_character(Su3Rep::new(0, 1));
        let charge = torus::u1_character(3);
        let vector = torus::spin4_character([1, 1]);
        let scalar_pair = triplet
            .multiply(&antitriplet)
            .tensor_product::<1, 3>(&charge.multiply(&charge.adams(&(-1).into())))
            .expect("rank three");
        let gauge_and_lorentz = scalar_pair
            .tensor_product::<2, 5>(&vector.multiply(&vector))
            .expect("rank five");
        assert_eq!(
            gauge_and_lorentz.normalized_haar(&[Su3, U1, Spin4]),
            Ok(BigRational::from_integer(1.into()))
        );
        assert_eq!(
            triplet.normalized_haar(&[Su2]),
            Err(TorusError::HaarRank {
                polynomial: 2,
                factors: 1
            })
        );
        assert_eq!(
            triplet.tensor_product::<1, 2>(&charge),
            Err(TorusError::TensorRank {
                left: 2,
                right: 1,
                output: 2
            })
        );
        let doublet_squared = torus::su2_character(1).adams(&2.into());
        assert_eq!(
            doublet_squared.normalized_haar(&[Su2]),
            Ok(BigRational::from_integer((-1).into()))
        );
    }

    fn field(kind: FieldKind, gauge: GaugeRep, flavors: u16) -> Field {
        Field::new(
            kind,
            gauge,
            NonZeroU16::new(flavors).expect("nonzero test flavor count"),
        )
    }

    fn count(fields: &[Field], powers: &[u16], derivatives: u16) -> BigInt {
        hilbert_coefficient(fields, powers, derivatives).expect("valid test class")
    }
}
