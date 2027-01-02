//! Seitz operations and finite magnetic quotients by primitive translations.

use std::array::from_fn;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, Zero};

use super::{PointGroup, RationalVector, Rotation, SymmetryError, mod_one, normalize_vector};

/// The affine action `x ↦ R x + t`, with an optional time-reversal tag.
///
/// Translations are canonical representatives in `[0, 1)^3`. The tag acts on
/// reciprocal momenta and quantum amplitudes, not on the real-space coordinate.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Seitz {
    rotation: Rotation,
    translation: RationalVector,
    antiunitary: bool,
}

/// Spatial type of the coset, independent of the origin and translation representative.
///
/// A rotation or reflection means some lattice-equivalent representative has a
/// fixed point; a screw or glide means none does. This does not classify the
/// entire space group as symmorphic or nonsymmorphic.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SpatialKind {
    Identity,
    Translation,
    Rotation {
        order: usize,
    },
    Screw {
        order: usize,
    },
    Reflection,
    Glide,
    Inversion,
    /// The order is the order of the improper linear part itself.
    Rotoinversion {
        order: usize,
    },
}

/// Magnetic space group modulo its full unitary translation subgroup, Z³.
#[derive(Clone, Debug)]
pub struct MagneticGroup {
    point_group: PointGroup,
    operations: Vec<Seitz>,
}

impl Seitz {
    /// Reduces `translation` to the canonical lattice coset representative.
    ///
    /// # Errors
    /// Returns [`SymmetryError::ZeroDenominator`] for a malformed rational.
    pub fn new(
        rotation: Rotation,
        translation: RationalVector,
        antiunitary: bool,
    ) -> Result<Self, SymmetryError> {
        Ok(Self {
            rotation,
            translation: normalize_vector(translation)?.map(mod_one),
            antiunitary,
        })
    }

    #[must_use]
    pub fn identity() -> Self {
        Self {
            rotation: Rotation::identity(),
            translation: from_fn(|_| BigRational::zero()),
            antiunitary: false,
        }
    }

    #[must_use]
    pub fn rotation(&self) -> &Rotation {
        &self.rotation
    }

    #[must_use]
    pub fn translation(&self) -> &RationalVector {
        &self.translation
    }

    #[must_use]
    pub fn is_antiunitary(&self) -> bool {
        self.antiunitary
    }

    /// Composition in the quotient, applying `rhs` first.
    #[must_use]
    pub fn multiply(&self, rhs: &Self) -> Self {
        self.multiply_with_carry(rhs).0
    }

    /// The product and the exact lattice translation removed from `t + R t_rhs`.
    /// The carry multiplies the reduced product from the left.
    #[must_use]
    pub fn multiply_with_carry(&self, rhs: &Self) -> (Self, [BigInt; 3]) {
        let mut translation = self.rotation.act(&rhs.translation);
        for (coordinate, t) in translation.iter_mut().zip(&self.translation) {
            *coordinate += t;
        }
        let carry = translation
            .each_ref()
            .map(|coordinate| coordinate.floor().to_integer());
        for (coordinate, integer) in translation.iter_mut().zip(&carry) {
            *coordinate -= integer;
        }
        (
            Self {
                rotation: self.rotation.multiply(&rhs.rotation),
                translation,
                antiunitary: self.antiunitary ^ rhs.antiunitary,
            },
            carry,
        )
    }

    #[must_use]
    pub fn inverse(&self) -> Self {
        let rotation = self.rotation.inverse();
        let translation = rotation.act(&self.translation).map(|t| mod_one(-t));
        Self {
            rotation,
            translation,
            antiunitary: self.antiunitary,
        }
    }

    /// The unreduced reciprocal-space action `k ↦ (−1)^antiunitary R^(-T) k`.
    ///
    /// # Errors
    /// Returns [`SymmetryError::ZeroDenominator`] for a malformed rational.
    pub fn act_on_momentum(
        &self,
        momentum: &RationalVector,
    ) -> Result<RationalVector, SymmetryError> {
        Ok(self.reciprocal_image(&normalize_vector(momentum.clone())?))
    }

    /// Classifies the spatial part, ignoring time reversal.
    ///
    /// # Errors
    /// Returns [`SymmetryError::InfiniteOrderRotation`] for infinite-order linear parts.
    pub fn spatial_kind(&self) -> Result<SpatialKind, SymmetryError> {
        use SpatialKind::*;
        let order = self
            .rotation
            .order()
            .ok_or(SymmetryError::InfiniteOrderRotation)?;
        let kind = if order == 1 {
            if self.translation.iter().all(Zero::is_zero) {
                Identity
            } else {
                Translation
            }
        } else if self.rotation.is_proper() {
            if self.has_fixed_point_representative(order, 1) {
                Rotation { order }
            } else {
                Screw { order }
            }
        } else if self.rotation.trace() == BigInt::from(1) {
            if self.has_fixed_point_representative(order, 2) {
                Reflection
            } else {
                Glide
            }
        } else if self.rotation.trace() == BigInt::from(-3) {
            Inversion
        } else {
            Rotoinversion { order }
        };
        Ok(kind)
    }

    pub(super) fn fixes_momentum(&self, momentum: &RationalVector) -> bool {
        self.reciprocal_image(momentum)
            .into_iter()
            .zip(momentum)
            .all(|(moved, k)| (moved - k).is_integer())
    }

    fn reciprocal_image(&self, momentum: &RationalVector) -> RationalVector {
        let transformed = self.rotation.reciprocal_action(momentum);
        if self.antiunitary {
            transformed.map(|k| -k)
        } else {
            transformed
        }
    }

    fn has_fixed_point_representative(&self, order: usize, fixed_rank: usize) -> bool {
        // For S = sum(R^j), a representative can fix a point iff St lies in S Z³.
        let columns = from_fn(|j| {
            let mut column = from_fn(|i| BigRational::from_integer(BigInt::from(i == j)));
            let mut sum = column.clone();
            for _ in 1..order {
                column = self.rotation.act(&column);
                for (entry, next) in sum.iter_mut().zip(&column) {
                    *entry += next;
                }
            }
            sum.map(|x| x.to_integer())
        });
        let projected: RationalVector = from_fn(|i| {
            columns
                .iter()
                .zip(&self.translation)
                .map(|(column, t)| t * &column[i])
                .sum()
        });
        if !projected.iter().all(BigRational::is_integer) {
            return false;
        }
        let candidate = projected.map(|x| x.to_integer());
        is_in_column_lattice(columns, &candidate, fixed_rank)
    }
}

impl MagneticGroup {
    /// Generates all distinct Seitz cosets, with the identity first.
    ///
    /// # Errors
    /// Rejects infinite point closure and any generated unitary translation
    /// outside Z³. A fractional pure *antiunitary* translation is allowed.
    pub fn generated_by(generators: &[Seitz]) -> Result<Self, SymmetryError> {
        let rotations: Vec<_> = generators.iter().map(|op| op.rotation.clone()).collect();
        let point_group = PointGroup::generated_by(&rotations)?;
        let mut operations = vec![Seitz::identity()];
        let mut cursor = 0;
        while cursor < operations.len() {
            for generator in generators {
                let product = operations[cursor].multiply(generator);
                let existing = operations.iter().find(|op| {
                    op.rotation == product.rotation && op.antiunitary == product.antiunitary
                });
                match existing {
                    Some(op) if op != &product => {
                        return Err(SymmetryError::NonPrimitiveTranslation);
                    }
                    Some(_) => {}
                    None => operations.push(product),
                }
            }
            cursor += 1;
        }
        Ok(Self {
            point_group,
            operations,
        })
    }

    /// The spatial projection, retaining rotations of antiunitary elements.
    #[must_use]
    pub fn point_group(&self) -> &PointGroup {
        &self.point_group
    }

    #[must_use]
    pub fn operations(&self) -> &[Seitz] {
        &self.operations
    }
}

fn is_in_column_lattice(columns: [[BigInt; 3]; 3], candidate: &[BigInt; 3], rank: usize) -> bool {
    // The top determinantal divisor is the index in the saturated lattice.
    // Appending St cannot enlarge the rational span; the index must stay fixed.
    let columns = [&columns[0], &columns[1], &columns[2]];
    let minors = |vectors: &[&[BigInt; 3]]| -> BigInt {
        let mut divisor = BigInt::zero();
        for (j, column) in vectors.iter().enumerate() {
            for row in 0..3 {
                if rank == 1 {
                    divisor = gcd(divisor, column[row].clone());
                } else {
                    for previous in &vectors[..j] {
                        for i in 0..row {
                            divisor = gcd(
                                divisor,
                                &column[row] * &previous[i] - &column[i] * &previous[row],
                            );
                        }
                    }
                }
            }
        }
        divisor
    };
    minors(&columns) == minors(&[columns[0], columns[1], columns[2], candidate])
}

fn gcd(mut a: BigInt, mut b: BigInt) -> BigInt {
    while !b.is_zero() {
        (a, b) = (b.clone(), a % b);
    }
    a.abs()
}
