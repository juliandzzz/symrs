//! O(4) parity-reflection grading (P+ / P-) via the disconnected O-(4) Haar integral.
//!
//! Decomposes the connected SO(4) operator Hilbert series `H_+` into parity-even
//! (`P_+ = (H_+ + H_-) / 2`) and parity-odd (`P_- = (H_+ - H_-) / 2`) sectors using
//! the folded `O_-(4)` torus with vector eigenvalues `{x, x^{-1}, 1, -1}` and
//! Haar measure `(1/2)(1 - x^2)(1 - x^{-2}) dx / (2 pi i x)`.

use std::cmp::Ordering;

use num_bigint::{BigInt, Sign};
use num_traits::Zero;

use super::{
    Component, Field, HilbertError, HilbertSeries, OperatorClass, count_class, project_classes,
};

/// Intrinsic spatial parity eigenvalue for a parity-invariant scalar species.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum Parity {
    /// Scalar (+1 under spatial reflection).
    #[default]
    Even,
    /// Pseudoscalar (-1 under spatial reflection).
    Odd,
}

impl Parity {
    /// Returns `+1` for [`Parity::Even`] and `-1` for [`Parity::Odd`].
    pub const fn sign(self) -> i8 {
        match self {
            Self::Even => 1,
            Self::Odd => -1,
        }
    }
}

/// O(4) parity-graded Hilbert series split into parity-even (`P_+`) and parity-odd (`P_-`) sectors.
///
/// Self-conjugate operator classes (`powers == P(powers)`) are split individually across
/// `even` and `odd` so `even[c] + odd[c] == total[c]`. Non-self-conjugate conjugate pairs
/// `{c, P(c)}` combine into equal numbers of parity-even and parity-odd operators, recorded
/// under the lexicographically larger orbit representative (`c > P(c)`), while `total` retains
/// both chiral classes separately.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ParityHilbertSeries {
    even: HilbertSeries,
    odd: HilbertSeries,
    total: HilbertSeries,
}

impl ParityHilbertSeries {
    pub const fn max_dimension_twice(&self) -> u16 {
        self.total.max_dimension_twice()
    }

    /// Parity-even (`P_+`) graded Hilbert series.
    pub fn even(&self) -> &HilbertSeries {
        &self.even
    }

    /// Parity-odd (`P_-`) graded Hilbert series.
    pub fn odd(&self) -> &HilbertSeries {
        &self.odd
    }

    /// Total connected SO(4) Hilbert series (`P_+ + P_-`).
    pub fn total(&self) -> &HilbertSeries {
        &self.total
    }

    /// Returns `(P_+, P_-)` totals at this doubled dimension, or `None` past truncation.
    pub fn total_at_dimension_twice(&self, dimension_twice: u16) -> Option<(BigInt, BigInt)> {
        Some((
            self.even.total_at_dimension_twice(dimension_twice)?,
            self.odd.total_at_dimension_twice(dimension_twice)?,
        ))
    }
}

/// Enumerates O(4) parity-graded operator classes through `max_dimension_twice`.
///
/// Every chiral species (`Left`) must be matched by a `Right` species of the same kind,
/// gauge representation, and flavor count. All scalar species default to [`Parity::Even`].
///
/// # Errors
///
/// Returns [`HilbertError::UnpairedChiralField`] for a missing parity partner,
/// or an error on cancellation or workspace exhaustion.
pub fn hilbert_series_parity(
    fields: &[Field],
    max_dimension_twice: u16,
) -> Result<ParityHilbertSeries, HilbertError> {
    series_parity_inner(fields, None, max_dimension_twice)
}

/// Enumerates O(4) parity-graded operator classes with explicit intrinsic scalar parities.
///
/// `scalar_parities` provides one [`Parity`] per ordinary or shift-symmetric
/// scalar in `fields`, in appearance order.
///
/// # Errors
///
/// As for [`hilbert_series_parity`], plus [`HilbertError::ScalarParityCount`]
/// if the number of parities does not match the number of scalar fields.
pub fn hilbert_series_parity_with_scalar_parities(
    fields: &[Field],
    scalar_parities: &[Parity],
    max_dimension_twice: u16,
) -> Result<ParityHilbertSeries, HilbertError> {
    series_parity_inner(fields, Some(scalar_parities), max_dimension_twice)
}

/// Counts `(P_+, P_-)` for a single operator class (or its parity orbit if non-self-conjugate).
///
/// For a self-conjugate class (`powers == P(powers)`), `P_+ + P_-` equals the connected
/// SO(4) multiplicity. For a non-self-conjugate class, the combined orbit `{powers, P(powers)}`
/// contributes equal even and odd counts `(H_+, H_+)`.
///
/// # Errors
///
/// As for [`hilbert_series_parity`], plus [`HilbertError::FieldPowerCount`]
/// if the powers do not match the number of species.
pub fn hilbert_parity_coefficient(
    fields: &[Field],
    field_powers: &[u16],
    derivatives: u16,
) -> Result<(BigInt, BigInt), HilbertError> {
    coefficient_parity_inner(fields, None, field_powers, derivatives)
}

/// Counts `(P_+, P_-)` for a single class with explicit intrinsic scalar parities.
///
/// # Errors
///
/// As for [`hilbert_parity_coefficient`], plus [`HilbertError::ScalarParityCount`]
/// if the number of parities does not match the number of scalar fields.
pub fn hilbert_parity_coefficient_with_scalar_parities(
    fields: &[Field],
    scalar_parities: &[Parity],
    field_powers: &[u16],
    derivatives: u16,
) -> Result<(BigInt, BigInt), HilbertError> {
    coefficient_parity_inner(fields, Some(scalar_parities), field_powers, derivatives)
}

struct ParityLayout {
    pairs: Vec<(usize, usize)>,
    odd_scalars: Vec<usize>,
}

fn series_parity_inner(
    fields: &[Field],
    scalar_parities: Option<&[Parity]>,
    max_dimension_twice: u16,
) -> Result<ParityHilbertSeries, HilbertError> {
    let layout = ParityLayout::new(fields, scalar_parities)?;
    let evaluated = project_classes(fields, max_dimension_twice, |dimension, class| {
        let powers = class.field_powers();
        let order = layout.compare_conjugate(powers);
        if order.is_lt() {
            return Ok(None);
        }
        let total = count_class(fields, powers, class.derivatives(), Component::Connected)?;
        if total.is_zero() {
            return Ok(None);
        }
        let partner = order.is_gt().then(|| {
            let mut conjugated = powers.to_vec();
            for &(i, j) in &layout.pairs {
                conjugated.swap(i, j);
            }
            OperatorClass::new(conjugated, class.derivatives())
        });
        let (even, odd) = if partner.is_some() {
            (total.clone(), total.clone())
        } else {
            layout.split(fields, powers, class.derivatives(), &total)?
        };
        Ok(Some((dimension, class, partner, even, odd, total)))
    })?;

    let mut even_terms = Vec::new();
    let mut odd_terms = Vec::new();
    let mut total_terms = Vec::new();
    for (dimension, class, partner, even, odd, total) in evaluated {
        if !even.is_zero() {
            even_terms.push((dimension, class.clone(), even));
        }
        if !odd.is_zero() {
            odd_terms.push((dimension, class.clone(), odd));
        }
        if let Some(conj) = partner {
            total_terms.push((dimension, conj, total.clone()));
        }
        total_terms.push((dimension, class, total));
    }
    Ok(ParityHilbertSeries {
        even: HilbertSeries::from_terms(max_dimension_twice, even_terms),
        odd: HilbertSeries::from_terms(max_dimension_twice, odd_terms),
        total: HilbertSeries::from_terms(max_dimension_twice, total_terms),
    })
}

fn coefficient_parity_inner(
    fields: &[Field],
    scalar_parities: Option<&[Parity]>,
    field_powers: &[u16],
    derivatives: u16,
) -> Result<(BigInt, BigInt), HilbertError> {
    if fields.len() != field_powers.len() {
        return Err(HilbertError::FieldPowerCount {
            expected: fields.len(),
            actual: field_powers.len(),
        });
    }
    let layout = ParityLayout::new(fields, scalar_parities)?;
    let total = count_class(fields, field_powers, derivatives, Component::Connected)?;
    if total.is_zero() {
        return Ok((BigInt::ZERO, BigInt::ZERO));
    }
    if !layout.compare_conjugate(field_powers).is_eq() {
        return Ok((total.clone(), total));
    }
    layout.split(fields, field_powers, derivatives, &total)
}

impl ParityLayout {
    fn new(fields: &[Field], scalar_parities: Option<&[Parity]>) -> Result<Self, HilbertError> {
        symrs_core::check_cancelled_now()?;
        let scalar_count = fields
            .iter()
            .filter(|field| field.kind().chiral().is_none())
            .count();
        if let Some(parities) = scalar_parities
            && parities.len() != scalar_count
        {
            return Err(HilbertError::ScalarParityCount {
                expected: scalar_count,
                actual: parities.len(),
            });
        }
        let mut matched = Vec::new();
        matched.try_reserve_exact(fields.len())?;
        matched.resize(fields.len(), false);
        let mut pairs = Vec::new();
        pairs.try_reserve_exact((fields.len() - scalar_count) / 2)?;
        let mut odd_scalars = Vec::new();
        let mut scalar_idx = 0;
        for (index, &field) in fields.iter().enumerate() {
            symrs_core::check_cancelled()?;
            if matched[index] {
                continue;
            }
            let Some(chiral) = field.kind().chiral() else {
                if scalar_parities.is_some_and(|sp| sp[scalar_idx] == Parity::Odd) {
                    odd_scalars.try_reserve(1)?;
                    odd_scalars.push(index);
                }
                scalar_idx += 1;
                continue;
            };
            let partner = Field::new(chiral.parity_partner, field.gauge(), field.flavors());
            let other = (index + 1..fields.len())
                .find(|&j| !matched[j] && fields[j] == partner)
                .ok_or(HilbertError::UnpairedChiralField { index })?;
            matched[other] = true;
            pairs.push((index, other));
        }
        Ok(Self { pairs, odd_scalars })
    }

    // Pairs are ordered by their first index, so the first unequal pair
    // fixes the orbit representative without allocating the conjugate.
    fn compare_conjugate(&self, powers: &[u16]) -> Ordering {
        self.pairs
            .iter()
            .map(|&(i, j)| powers[i].cmp(&powers[j]))
            .find(|ordering| !ordering.is_eq())
            .unwrap_or(Ordering::Equal)
    }

    fn split(
        &self,
        fields: &[Field],
        powers: &[u16],
        derivatives: u16,
        total: &BigInt,
    ) -> Result<(BigInt, BigInt), HilbertError> {
        let mut trace = count_class(fields, powers, derivatives, Component::Reflected)?;
        // Intrinsic parity is constant on a whole multigraded class, regardless
        // of the jet level or cycle partition of each scalar.
        for &index in &self.odd_scalars {
            if powers[index] % 2 == 1 {
                trace = -trace;
            }
        }
        let sum = total + &trace;
        let diff = total - &trace;
        debug_assert!((&sum % 2_u8).is_zero() && (&diff % 2_u8).is_zero());
        let even = sum / 2_u8;
        let odd = diff / 2_u8;
        debug_assert!(even.sign() != Sign::Minus && odd.sign() != Sign::Minus);
        Ok((even, odd))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hilbert::{Chirality, FieldKind, GaugeRep, Su3Rep, hilbert_series};
    use num_traits::One;
    use std::num::NonZeroU16;

    fn field(kind: FieldKind, gauge: GaugeRep, flavors: u16) -> Field {
        Field::new(
            kind,
            gauge,
            NonZeroU16::new(flavors).expect("nonzero test flavor count"),
        )
    }

    #[test]
    fn majorana_gravitino_series_pairs_helicities_and_fixes_the_mixed_quartic() {
        let fields = [Chirality::Right, Chirality::Left]
            .map(|side| field(FieldKind::gravitino_curvature(side), GaugeRep::default(), 1));
        let connected = hilbert_series(&fields, 20).unwrap();
        let parity = hilbert_series_parity(&fields, 20).unwrap();
        assert_eq!(parity.total(), &connected);

        // Each helicity has a singlet in its second and fourth exterior powers.
        // Parity exchanges the pure powers and fixes the product of the bilinears.
        assert_eq!(connected.total_at_dimension_twice(10), Some(2.into()));
        assert_eq!(connected.total_at_dimension_twice(20), Some(3.into()));
        assert_eq!(
            parity.total_at_dimension_twice(10),
            Some((1.into(), 1.into()))
        );
        assert_eq!(
            parity.total_at_dimension_twice(20),
            Some((2.into(), 1.into()))
        );
    }

    #[test]
    fn gravitino_parity_requires_the_same_spin_on_the_opposite_side() {
        let fields = [
            FieldKind::gravitino_curvature(Chirality::Right),
            FieldKind::Weyl(Chirality::Left),
        ]
        .map(|kind| field(kind, GaugeRep::default(), 1));
        assert_eq!(
            hilbert_series_parity(&fields, 10),
            Err(HilbertError::UnpairedChiralField { index: 0 })
        );
    }

    #[test]
    fn weyl_and_majorana_gravitino_parity_through_dimension_14() {
        use Chirality::{Left, Right};
        let fields = [
            FieldKind::WeylCurvature(Left),
            FieldKind::WeylCurvature(Right),
            FieldKind::gravitino_curvature(Left),
            FieldKind::gravitino_curvature(Right),
        ]
        .map(|kind| field(kind, GaugeRep::default(), 1));
        let series = hilbert_series_parity(&fields, 28).unwrap();
        // Independent Spin(4) and reflected SU(2) character projections, before SUSY.
        let expected = [
            (1, 1),
            (1, 1),
            (1, 1),
            (1, 1),
            (2, 1),
            (3, 3),
            (6, 5),
            (8, 8),
            (16, 14),
            (22, 22),
            (52, 50),
        ];
        for (dimension, (even, odd)) in (4..=14).zip(expected) {
            assert_eq!(
                series.total_at_dimension_twice(2 * dimension),
                Some((even.into(), odd.into())),
                "dimension {dimension}"
            );
        }
        // D C_L C_R ψ_L ψ_R is odd, fixing the sign of a single reflected pair.
        assert_eq!(
            hilbert_parity_coefficient(&fields, &[1, 1, 1, 1], 1).unwrap(),
            (BigInt::ZERO, BigInt::one())
        );
        assert_eq!(
            hilbert_parity_coefficient(&fields, &[0, 0, 2, 2], 0).unwrap(),
            (BigInt::one(), BigInt::ZERO)
        );
    }

    #[test]
    fn pure_4d_gravity_parity_hilbert_series_through_dim_16() {
        let grav = [
            field(
                FieldKind::WeylCurvature(Chirality::Left),
                GaugeRep::default(),
                1,
            ),
            field(
                FieldKind::WeylCurvature(Chirality::Right),
                GaugeRep::default(),
                1,
            ),
        ];
        let series = hilbert_series_parity(&grav, 32).expect("paired Weyl curvatures");
        let expected = [
            (8, 1, 1),
            (12, 1, 1),
            (16, 2, 1),
            (20, 4, 3),
            (24, 11, 8),
            (28, 23, 20),
            (32, 78, 70),
        ];
        for (dim_twice, even, odd) in expected {
            assert_eq!(
                series.total_at_dimension_twice(dim_twice),
                Some((BigInt::from(even), BigInt::from(odd))),
                "dim {}",
                dim_twice / 2
            );
            assert_eq!(
                series.total().total_at_dimension_twice(dim_twice),
                Some(BigInt::from(even + odd)),
                "total dim {}",
                dim_twice / 2
            );
        }
        // Dim-16 self-conjugate sector (3, 3, 4) (C_L^3 C_R^3 D^4): P+ = 9, P- = 5 (total 14).
        assert_eq!(
            hilbert_parity_coefficient(&grav, &[3, 3], 4).unwrap(),
            (BigInt::from(9), BigInt::from(5))
        );
        let even_334 = series
            .even()
            .terms()
            .find(|(d, c, _)| *d == 32 && c.field_powers() == [3, 3] && c.derivatives() == 4)
            .map(|(_, _, count)| count.clone());
        let odd_334 = series
            .odd()
            .terms()
            .find(|(d, c, _)| *d == 32 && c.field_powers() == [3, 3] && c.derivatives() == 4)
            .map(|(_, _, count)| count.clone());
        assert_eq!(even_334, Some(BigInt::from(9)));
        assert_eq!(odd_334, Some(BigInt::from(5)));
    }

    #[test]
    fn einstein_maxwell_dim_14_joint_neutral_parity_split() {
        let fields = [
            field(
                FieldKind::WeylCurvature(Chirality::Left),
                GaugeRep::default(),
                1,
            ),
            field(
                FieldKind::WeylCurvature(Chirality::Right),
                GaugeRep::default(),
                1,
            ),
            field(
                FieldKind::FieldStrength(Chirality::Left),
                GaugeRep::default(),
                1,
            ),
            field(
                FieldKind::FieldStrength(Chirality::Right),
                GaugeRep::default(),
                1,
            ),
        ];
        let series = hilbert_series_parity(&fields, 28).expect("paired Einstein-Maxwell");
        let neutral_even: BigInt = series
            .even()
            .terms()
            .filter(|(d, c, _)| {
                *d == 28
                    && c.field_powers()[0] == c.field_powers()[1]
                    && c.field_powers()[2] == c.field_powers()[3]
            })
            .map(|(_, _, count)| count.clone())
            .sum();
        let neutral_odd: BigInt = series
            .odd()
            .terms()
            .filter(|(d, c, _)| {
                *d == 28
                    && c.field_powers()[0] == c.field_powers()[1]
                    && c.field_powers()[2] == c.field_powers()[3]
            })
            .map(|(_, _, count)| count.clone())
            .sum();
        assert_eq!(
            (neutral_even, neutral_odd),
            (BigInt::from(23), BigInt::from(8))
        );
    }

    #[test]
    fn scalar_pseudoscalar_gauge_and_fermion_parity_invariants() {
        let axion_maxwell = [
            field(FieldKind::Scalar, GaugeRep::default(), 1),
            field(
                FieldKind::FieldStrength(Chirality::Left),
                GaugeRep::default(),
                1,
            ),
            field(
                FieldKind::FieldStrength(Chirality::Right),
                GaugeRep::default(),
                1,
            ),
        ];
        // Pseudoscalar * F_L^2 F_R^2 (dim 9) is strictly parity-odd.
        assert_eq!(
            hilbert_parity_coefficient_with_scalar_parities(
                &axion_maxwell,
                &[Parity::Odd],
                &[1, 2, 2],
                0,
            )
            .unwrap(),
            (BigInt::ZERO, BigInt::one())
        );
        // Scalar * F_L^2 F_R^2 (dim 9) is strictly parity-even.
        assert_eq!(
            hilbert_parity_coefficient(&axion_maxwell, &[1, 2, 2], 0).unwrap(),
            (BigInt::one(), BigInt::ZERO)
        );

        // SU(2) Yang-Mills self-conjugate quartic (2, 2, 0) has two P+ invariants.
        let ym = [
            field(
                FieldKind::FieldStrength(Chirality::Left),
                GaugeRep::new(Su3Rep::default(), 2, 0),
                1,
            ),
            field(
                FieldKind::FieldStrength(Chirality::Right),
                GaugeRep::new(Su3Rep::default(), 2, 0),
                1,
            ),
        ];
        assert_eq!(
            hilbert_parity_coefficient(&ym, &[2, 2], 0).unwrap(),
            (BigInt::from(2), BigInt::ZERO)
        );

        // Two-flavor Majorana/Dirac Weyl pair: dim 6 (2,2,0) splits 6 P+ / 3 P-,
        // and conserved vector current at (1,1,1) cancels to (0, 0).
        let fermions = [
            field(FieldKind::Weyl(Chirality::Left), GaugeRep::default(), 2),
            field(FieldKind::Weyl(Chirality::Right), GaugeRep::default(), 2),
        ];
        assert_eq!(
            hilbert_parity_coefficient(&fermions, &[2, 2], 0).unwrap(),
            (BigInt::from(6), BigInt::from(3))
        );
        assert_eq!(
            hilbert_parity_coefficient(&fermions, &[1, 1], 1).unwrap(),
            (BigInt::ZERO, BigInt::ZERO)
        );

        // Pseudoreal SU(2) doublet fermion conserved current at (1,1,1) also cancels.
        let doublet_fermions = [
            field(
                FieldKind::Weyl(Chirality::Left),
                GaugeRep::new(Su3Rep::default(), 1, 0),
                2,
            ),
            field(
                FieldKind::Weyl(Chirality::Right),
                GaugeRep::new(Su3Rep::default(), 1, 0),
                2,
            ),
        ];
        assert_eq!(
            hilbert_parity_coefficient(&doublet_fermions, &[1, 1], 1).unwrap(),
            (BigInt::ZERO, BigInt::ZERO)
        );

        // Unpaired chiral field and mismatched scalar parities fail fast.
        assert_eq!(
            hilbert_series_parity(&[grav_left()], 8),
            Err(HilbertError::UnpairedChiralField { index: 0 })
        );
        assert_eq!(
            hilbert_series_parity_with_scalar_parities(&axion_maxwell, &[], 8),
            Err(HilbertError::ScalarParityCount {
                expected: 1,
                actual: 0,
            })
        );
    }

    fn grav_left() -> Field {
        field(
            FieldKind::WeylCurvature(Chirality::Left),
            GaugeRep::default(),
            1,
        )
    }
}
