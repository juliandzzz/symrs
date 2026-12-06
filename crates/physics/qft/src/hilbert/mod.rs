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
mod tests {
    use super::*;
    use character::{su2_character, su2_singlet, su3_character, su3_singlet};
    use plethysm::ibp_euler_coefficient;

    #[test]
    fn weyl_constant_terms_normalize_haar() {
        let doublet = su2_character(1);
        assert_eq!(su2_singlet(&doublet), BigInt::ZERO);
        assert_eq!(su2_singlet(&doublet.multiply(&doublet)), 1.into());
        assert_eq!(su2_singlet(&doublet.scaled_weights(2)), (-1).into());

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
        assert_eq!(su3_singlet(&triplet.scaled_weights(3)), 1.into());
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
        let series = hilbert_series(&[scalar], 16);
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
    fn delta_h_removes_spurious_vacuum_and_singleton_terms() {
        let scalar = field(FieldKind::Scalar, GaugeRep::default(), 1);
        let photon = field(
            FieldKind::FieldStrength(Chirality::Left),
            GaugeRep::default(),
            1,
        );
        assert_eq!(ibp_euler_coefficient(&[], 4), 1.into());
        assert_eq!(ibp_euler_coefficient(&[(scalar, 1)], 2), (-1).into());
        assert_eq!(ibp_euler_coefficient(&[(photon, 1)], 2), 1.into());
        assert_eq!(count(&[], &[], 4), BigInt::ZERO);
        assert_eq!(count(&[scalar], &[1], 2), BigInt::ZERO);
        assert_eq!(count(&[photon], &[1], 2), BigInt::ZERO);
    }

    #[test]
    fn delta_h_restores_conserved_bilinear_currents() {
        let real_pair = field(FieldKind::Scalar, GaugeRep::default(), 2);
        let pseudoreal = field(FieldKind::Scalar, GaugeRep::new(Su3Rep::default(), 1, 0), 1);
        for scalar in [real_pair, pseudoreal] {
            assert_eq!(ibp_euler_coefficient(&[(scalar, 2)], 2), (-1).into());
            assert_eq!(count(&[scalar], &[2], 2), BigInt::ZERO);
        }

        let charge = |q| GaugeRep::new(Su3Rep::default(), 0, q);
        let fields = [
            field(FieldKind::Scalar, charge(1), 2),
            field(FieldKind::Scalar, charge(-1), 3),
        ];
        assert_eq!(
            ibp_euler_coefficient(&[(fields[0], 1), (fields[1], 1)], 2),
            (-6).into()
        );
        assert_eq!(count(&fields, &[1, 1], 0), 6.into());
        assert_eq!(count(&fields, &[1, 1], 2), BigInt::ZERO);
        assert_eq!(count(&fields, &[3, 1], 0), BigInt::ZERO);

        let left = field(FieldKind::Weyl(Chirality::Left), charge(1), 1);
        let right = field(FieldKind::Weyl(Chirality::Right), charge(-1), 1);
        assert_eq!(
            ibp_euler_coefficient(&[(left, 1), (right, 1)], 1),
            (-1).into()
        );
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
    fn parallel_series_keeps_exact_order_and_coefficients() {
        let scalar = field(FieldKind::Scalar, GaugeRep::default(), 1);
        let fields = [scalar, scalar];
        let series = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("test thread pool")
                .install(|| hilbert_series(&fields, 16))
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
