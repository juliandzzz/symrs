//! Exact spin-half lifts in an invariant positive-definite lattice metric.

use std::array::from_fn;
use std::collections::BTreeMap;

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};

use super::{PointGroup, RationalVector, Rotation};

/// The central sign of a lift relative to the canonical quaternion section.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SpinSign {
    Positive,
    Negative,
}

/// Pullback of SU(2) → SO(3) along the axial action `R ↦ det(R) R`.
///
/// The frame is obtained by exact Gram–Schmidt from the invariant metric
/// `Σ_R RᵀR` in the input lattice basis. In that right-handed orthonormal
/// frame the canonical lift has first nonzero quaternion component positive.
/// In particular inversion lifts to the identity (orbital inversion parity is
/// separate), and a mirror lifts to a π rotation about its normal.
#[derive(Clone, Debug)]
pub struct SpinDoubleCover {
    lifts: BTreeMap<Rotation, Quaternion>,
    frame: SpinFrame,
}

impl SpinDoubleCover {
    #[must_use]
    pub fn new(group: &PointGroup) -> Self {
        let frame = SpinFrame::new(group);
        let lifts = group
            .rotations()
            .map(|rotation| (rotation.clone(), frame.lift(rotation)))
            .collect();
        Self { lifts, frame }
    }

    /// Order of the underlying crystallographic point group.
    #[must_use]
    pub fn base_group_order(&self) -> usize {
        self.lifts.len()
    }

    /// The exact signed squares of the normalized `(w, x, y, z)` components.
    ///
    /// Recover each component from its sign and the square root of its
    /// magnitude. These encode the actual SU(2) matrix
    /// `w I − i (x σ_x + y σ_y + z σ_z)` without rounding or algebraic-number
    /// approximation. Returns `None` for a rotation outside the point group.
    #[must_use]
    pub fn quaternion_signed_squares(
        &self,
        rotation: &Rotation,
        sign: SpinSign,
    ) -> Option<[BigRational; 4]> {
        Some(self.frame.signed_squares(self.lifts.get(rotation)?, sign))
    }

    /// The sign in `lift(left) lift(right) = sign lift(left right)` for
    /// canonical lifts. Multiply by the signs of both operands for the full
    /// double-cover product. Returns `None` for a nonmember.
    #[must_use]
    pub fn product_sign(&self, left: &Rotation, right: &Rotation) -> Option<SpinSign> {
        let left = self.lifts.get(left)?;
        let right = self.lifts.get(right)?;
        Some(self.frame.product_sign(left, right))
    }
}

/// Coordinates in the orthogonal (not normalized) frame with norms squared dᵢ.
#[derive(Clone, Debug)]
struct SpinFrame {
    basis: [RationalVector; 3],
    dual: [RationalVector; 3],
    metric: RationalVector,
}

impl SpinFrame {
    fn new(group: &PointGroup) -> Self {
        let gram: [RationalVector; 3] = from_fn(|i| {
            from_fn(|j| {
                let component = group
                    .rotations()
                    .flat_map(|rotation| rotation.matrix().iter().map(move |row| &row[i] * &row[j]))
                    .sum();
                BigRational::from_integer(component)
            })
        });
        let mut basis: [RationalVector; 3] = from_fn(|i| {
            from_fn(|j| {
                if i == j {
                    BigRational::one()
                } else {
                    BigRational::zero()
                }
            })
        });
        let mut dual: [RationalVector; 3] = from_fn(|_| from_fn(|_| BigRational::zero()));
        let mut metric = from_fn(|_| BigRational::zero());
        for i in 0..3 {
            for j in 0..i {
                let projection = dot(&dual[j], &basis[i]);
                basis[i] = from_fn(|k| &basis[i][k] - &projection * &basis[j][k]);
            }
            let covector = gram.each_ref().map(|row| dot(row, &basis[i]));
            metric[i] = dot(&covector, &basis[i]);
            dual[i] = covector.map(|coordinate| coordinate / &metric[i]);
        }
        Self {
            basis,
            dual,
            metric,
        }
    }

    fn lift(&self, rotation: &Rotation) -> Quaternion {
        Quaternion::lift(&self.proper_rotation(rotation), &self.metric)
    }

    fn signed_squares(&self, q: &Quaternion, sign: SpinSign) -> [BigRational; 4] {
        let [w, x, y, z] = &q.0;
        let [a, b, c] = &self.metric;
        let squares = [w * w, x * x * b * c, y * y * c * a, z * z * a * b];
        let norm: BigRational = squares.iter().sum();
        from_fn(|i| {
            let magnitude = &squares[i] / &norm;
            if q.0[i].is_negative() ^ (sign == SpinSign::Negative) {
                -magnitude
            } else {
                magnitude
            }
        })
    }

    fn product_sign(&self, left: &Quaternion, right: &Quaternion) -> SpinSign {
        let product = left.multiply(right, &self.metric);
        if product.leading_component().is_negative() {
            SpinSign::Negative
        } else {
            SpinSign::Positive
        }
    }

    fn proper_rotation(&self, rotation: &Rotation) -> [RationalVector; 3] {
        let mut images = self.basis.each_ref().map(|vector| rotation.act(vector));
        if !rotation.is_proper() {
            images = images.map(|column| column.map(|value| -value));
        }
        self.dual
            .each_ref()
            .map(|dual| images.each_ref().map(|image| dot(dual, image)))
    }
}

/// An unnormalized quaternion whose vector coordinates multiply
/// `sqrt(d_y d_z)`, `sqrt(d_z d_x)`, and `sqrt(d_x d_y)` respectively.
/// These scales make both extraction and quaternion products rational.
#[derive(Clone, Debug)]
struct Quaternion([BigRational; 4]);

impl Quaternion {
    fn lift(rotation: &[RationalVector; 3], metric: &RationalVector) -> Self {
        let one = BigRational::one();
        let trace_plus_one = &one + &rotation[0][0] + &rotation[1][1] + &rotation[2][2];
        if !trace_plus_one.is_zero() {
            return Self(from_fn(|i| {
                if i == 0 {
                    return one.clone();
                }
                let j = i % 3;
                let k = (i + 1) % 3;
                (&rotation[k][j] / &metric[j] - &rotation[j][k] / &metric[k]) / &trace_plus_one
            }));
        }

        // For a half turn, a nonzero column of R + I spans the rotation axis.
        let axis = (0..3)
            .map(|j| {
                from_fn::<_, 3, _>(|i| {
                    if i == j {
                        &rotation[i][j] + &one
                    } else {
                        rotation[i][j].clone()
                    }
                })
            })
            .find(|column| column.iter().any(|entry| !entry.is_zero()))
            .expect("a proper half turn has a rotation axis");
        let axis_sign = axis
            .iter()
            .find(|value| !value.is_zero())
            .expect("nonzero axis")
            .signum();
        Self(from_fn(|i| {
            if i == 0 {
                BigRational::zero()
            } else {
                &axis_sign * &axis[i - 1] * &metric[i - 1]
            }
        }))
    }

    fn multiply(&self, rhs: &Self, metric: &RationalVector) -> Self {
        let [a, x, y, z] = &self.0;
        let [b, u, v, w] = &rhs.0;
        let [dx, dy, dz] = metric;
        Self([
            a * b - x * u * dy * dz - y * v * dz * dx - z * w * dx * dy,
            a * u + x * b + dx * (y * w - z * v),
            a * v + y * b + dy * (z * u - x * w),
            a * w + z * b + dz * (x * v - y * u),
        ])
    }

    fn leading_component(&self) -> &BigRational {
        self.0
            .iter()
            .find(|value| !value.is_zero())
            .expect("spin lifts are nonzero")
    }
}

fn dot(left: &RationalVector, right: &RationalVector) -> BigRational {
    left.iter().zip(right).map(|(x, y)| x * y).sum()
}
