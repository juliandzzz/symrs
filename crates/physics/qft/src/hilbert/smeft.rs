//! Standard Model conformal primaries, with Hermitian conjugates counted separately.
//!
//! Hypercharge is graded by the integer `6Y`. All matter fermions below are left-handed
//! Weyl fields; their adjoints and the two helicities of each gauge strength are distinct.
//! The convention for dimensions 5–7 follows Henning–Lu–Melia–Murayama, arXiv:1512.03433.

use std::num::NonZeroU16;

use num_bigint::BigInt;

use super::{
    Chirality, Field, FieldKind, GaugeRep, HilbertError, OperatorClass, Su3Rep, hilbert_series,
};

/// Ungraded flavors of the minimal Standard Model (no right-handed neutrino).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(usize)]
pub enum Multiplet {
    Higgs,
    QuarkDoublet,
    LeptonDoublet,
    UpAntiquark,
    DownAntiquark,
    Positron,
    Gluon,
    WeakStrength,
    HyperchargeStrength,
}

/// Operator dimensions certified against the independent SMEFT counts.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EftOrder {
    Five = 5,
    Six = 6,
    Seven = 7,
}

/// One nonzero multigraded coefficient after EOM, IBP and compact-group projection.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OperatorSector {
    class: OperatorClass,
    multiplicity: BigInt,
}

/// Refined Hilbert coefficients at one engineering dimension.
#[derive(Clone, Debug)]
pub struct SmeftBasis {
    order: EftOrder,
    generations: NonZeroU16,
    sectors: Vec<OperatorSector>,
}

/// Conventional one-generation, baryon-preserving Warsaw basis accounting.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WarsawCount {
    /// Number of already Hermitian representatives, using Hermitian bosonic combinations.
    pub hermitian: BigInt,
    /// Number of complex representatives, each accompanied by its Hermitian conjugate.
    pub complex: BigInt,
}

/// Enumerate Standard Model primaries using the same Haar/IBP projection as [`hilbert_series`].
/// This counts independent local operators, without constructing index contractions.
///
/// # Errors
/// Propagates cancellation and workspace allocation errors from [`hilbert_series`].
pub fn smeft_basis(order: EftOrder, generations: NonZeroU16) -> Result<SmeftBasis, HilbertError> {
    let dimension = 2 * order as u16;
    let hilbert = hilbert_series(&standard_model(generations), dimension)?;
    let sectors = hilbert
        .terms()
        .filter(|(d, _, _)| *d == dimension)
        .map(|(_, class, multiplicity)| OperatorSector {
            class: class.clone(),
            multiplicity: multiplicity.clone(),
        })
        .collect();
    Ok(SmeftBasis {
        order,
        generations,
        sectors,
    })
}

impl SmeftBasis {
    pub fn sectors(&self) -> &[OperatorSector] {
        &self.sectors
    }

    pub fn total(&self) -> BigInt {
        self.sectors.iter().map(|s| &s.multiplicity).sum()
    }

    /// Number of operators conserving baryon number, still including conjugates.
    pub fn baryon_conserving(&self) -> BigInt {
        self.sectors
            .iter()
            .filter(|s| s.baryon_number() == 0)
            .map(|s| &s.multiplicity)
            .sum()
    }

    /// At dimension six the Warsaw convention keeps Hermitian CP-even and CP-odd
    /// bosonic combinations, while writing a complex fermionic term only once + h.c.
    /// Flavor labels require a different orbit analysis for more than one generation.
    pub fn warsaw_representatives(&self) -> Option<WarsawCount> {
        if self.order != EftOrder::Six || self.generations != NonZeroU16::MIN {
            return None;
        }
        let hermitian: BigInt = self
            .sectors
            .iter()
            .filter(|s| {
                s.baryon_number() == 0
                    && (MATTER.iter().all(|&m| s.field_powers(m) == [0, 0])
                        || s.class
                            .field_powers()
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .all(|p| p[0] == p[1]))
            })
            .map(|s| &s.multiplicity)
            .sum();
        Some(WarsawCount {
            complex: (self.baryon_conserving() - &hermitian) / 2,
            hermitian,
        })
    }
}

impl OperatorSector {
    /// Multiplicity of the listed field and of its conjugate, in that order.
    pub fn field_powers(&self, field: Multiplet) -> [u16; 2] {
        let i = 2 * field as usize;
        [
            self.class.field_powers()[i],
            self.class.field_powers()[i + 1],
        ]
    }

    pub fn derivatives(&self) -> u16 {
        self.class.derivatives()
    }

    pub fn multiplicity(&self) -> &BigInt {
        &self.multiplicity
    }

    pub fn baryon_number(&self) -> i32 {
        let difference = |m| {
            let [field, conjugate] = self.field_powers(m);
            i32::from(field) - i32::from(conjugate)
        };
        (difference(Multiplet::QuarkDoublet)
            - difference(Multiplet::UpAntiquark)
            - difference(Multiplet::DownAntiquark))
            / 3
    }
}

const MATTER: [Multiplet; 5] = [
    Multiplet::QuarkDoublet,
    Multiplet::LeptonDoublet,
    Multiplet::UpAntiquark,
    Multiplet::DownAntiquark,
    Multiplet::Positron,
];

fn standard_model(generations: NonZeroU16) -> Vec<Field> {
    use Multiplet::{
        DownAntiquark, Gluon, Higgs, HyperchargeStrength, LeptonDoublet, Positron, QuarkDoublet,
        UpAntiquark, WeakStrength,
    };
    [
        Higgs,
        QuarkDoublet,
        LeptonDoublet,
        UpAntiquark,
        DownAntiquark,
        Positron,
        Gluon,
        WeakStrength,
        HyperchargeStrength,
    ]
    .into_iter()
    .flat_map(|species| {
        let (p, q, weak, y) = match species {
            Higgs => (0, 0, 1, 3),
            QuarkDoublet => (1, 0, 1, 1),
            LeptonDoublet => (0, 0, 1, -3),
            UpAntiquark => (0, 1, 0, -4),
            DownAntiquark => (0, 1, 0, 2),
            Positron => (0, 0, 0, 6),
            Gluon => (1, 1, 0, 0),
            WeakStrength => (0, 0, 2, 0),
            HyperchargeStrength => (0, 0, 0, 0),
        };
        [Chirality::Left, Chirality::Right].map(|chirality| {
            let (p, q, y) = match chirality {
                Chirality::Left => (p, q, y),
                Chirality::Right => (q, p, -y),
            };
            let (kind, flavors) = match species {
                Higgs => (FieldKind::Scalar, NonZeroU16::MIN),
                Gluon | WeakStrength | HyperchargeStrength => {
                    (FieldKind::FieldStrength(chirality), NonZeroU16::MIN)
                }
                _ => (FieldKind::Weyl(chirality), generations),
            };
            Field::new(kind, GaugeRep::new(Su3Rep::new(p, q), weak, y), flavors)
        })
    })
    .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weinberg_tensor_is_symmetric_in_flavor() {
        for n in [1_u16, 2, 3, 5, u16::MAX] {
            let flavors = BigInt::from(n);
            let symmetric_pairs = (&flavors * (&flavors + 1)) / 2;
            let basis = smeft_basis(
                EftOrder::Five,
                NonZeroU16::new(n).expect("nonzero generations"),
            )
            .unwrap();
            assert_eq!(basis.sectors().len(), 2);
            for sector in basis.sectors() {
                assert_eq!(sector.derivatives(), 0);
                let higgs = sector.field_powers(Multiplet::Higgs);
                assert!(matches!(higgs, [2, 0] | [0, 2]));
                assert_eq!(higgs, sector.field_powers(Multiplet::LeptonDoublet));
                assert_eq!(sector.multiplicity(), &symmetric_pairs);
            }
        }
    }

    #[test]
    fn dimension_six_and_seven_count_conjugates_separately() {
        let six = smeft_basis(EftOrder::Six, NonZeroU16::MIN).unwrap();
        assert_eq!(six.total(), 84.into());
        assert_eq!(six.baryon_conserving(), 76.into());
        let representatives = six
            .warsaw_representatives()
            .expect("one generation at dimension six");
        assert_eq!(representatives.hermitian, 42.into());
        assert_eq!(representatives.complex, 17.into());
        assert_eq!(
            representatives.hermitian + representatives.complex,
            59.into()
        );
        let seven = smeft_basis(EftOrder::Seven, NonZeroU16::MIN).unwrap();
        assert_eq!(seven.total(), 30.into());
        assert_eq!(seven.baryon_conserving(), 22.into());
        assert!(seven.warsaw_representatives().is_none());
    }

    #[test]
    fn three_generation_hilbert_coefficients_include_flavor_antisymmetries() {
        let flavors = NonZeroU16::new(3).expect("three generations");
        let six = smeft_basis(EftOrder::Six, flavors).unwrap();
        assert_eq!(six.total(), 3045.into());
        assert_eq!(six.baryon_conserving(), 2499.into());
        assert_eq!(
            smeft_basis(EftOrder::Seven, flavors).unwrap().total(),
            1542.into()
        );
    }
}
