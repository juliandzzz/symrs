//! Unit quaternions as rotors in the even subalgebra of Euclidean Clifford algebra.

use symrs::{
    Expr,
    clifford::{MetricSignature, Multivector},
};

use super::rotations::{Rotation, Vector3, certify_unit, dot, scale, sin_cos};
use super::scalar::{MechanicsError, MechanicsLimits, half, neg, prove_zero, sqrt, square, sub};

/// Selects a nonzero component for stable reconstruction from a rotation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum QuaternionChart {
    Scalar,
    X,
    Y,
    Z,
}

/// Hamilton unit quaternion `(w, x, y, z)`, acting actively on vectors.
#[derive(Clone, Debug)]
pub struct UnitQuaternion {
    scalar: Expr,
    vector: Vector3,
}

impl UnitQuaternion {
    pub fn try_new(
        scalar: Expr,
        vector: Vector3,
        limits: MechanicsLimits,
    ) -> Result<Self, MechanicsError> {
        limits.check(vector.iter().chain([&scalar]))?;
        let norm = Expr::add([square(&scalar), dot(&vector, &vector)]);
        if !prove_zero(&sub(norm, Expr::integer(1)), limits)? {
            return Err(MechanicsError::Unverified("unit quaternion norm"));
        }
        Ok(Self { scalar, vector })
    }

    pub fn from_axis_angle(
        axis: &Vector3,
        angle: Expr,
        limits: MechanicsLimits,
    ) -> Result<Self, MechanicsError> {
        limits.check(axis.iter().chain([&angle]))?;
        certify_unit(axis, limits)?;
        let (sine, scalar) = sin_cos(half(angle));
        let vector = scale(axis, &sine);
        limits.check(vector.iter().chain([&scalar]))?;
        Ok(Self { scalar, vector })
    }

    /// Reconstructs the representative whose selected component is positive.
    /// At a singular chart, choose another component; symbolic nonzero conditions are retained.
    pub fn from_rotation(
        rotation: &Rotation,
        chart: QuaternionChart,
        limits: MechanicsLimits,
    ) -> Result<Self, MechanicsError> {
        let r = rotation.coefficients();
        limits.check(r.iter().flatten())?;
        let trace = Expr::add((0..3).map(|i| r[i][i].clone()));
        let index = match chart {
            QuaternionChart::Scalar => None,
            QuaternionChart::X => Some(0),
            QuaternionChart::Y => Some(1),
            QuaternionChart::Z => Some(2),
        };
        let diagonal = match index {
            None => trace,
            Some(i) => sub(Expr::mul([Expr::integer(2), r[i][i].clone()]), trace),
        };
        let radicand = Expr::add([Expr::integer(1), diagonal]);
        if prove_zero(&radicand, limits)? {
            return Err(MechanicsError::Unverified(
                "nonzero quaternion chart component",
            ));
        }
        let pivot = half(sqrt(radicand)?);
        let inverse = Expr::pow(Expr::mul([Expr::integer(4), pivot.clone()]), -1)?;
        let antisymmetric = std::array::from_fn(|i| {
            let (j, k) = ((i + 1) % 3, (i + 2) % 3);
            sub(r[k][j].clone(), r[j][k].clone())
        });
        let (scalar, vector) = match index {
            None => (pivot, scale(&antisymmetric, &inverse)),
            Some(i) => (
                Expr::mul([antisymmetric[i].clone(), inverse.clone()]),
                std::array::from_fn(|j| {
                    if i == j {
                        pivot
                            .clone()
                            .with_conditions(inverse.domain_conditions().iter().cloned())
                    } else {
                        Expr::mul([
                            Expr::add([r[i][j].clone(), r[j][i].clone()]),
                            inverse.clone(),
                        ])
                    }
                }),
            ),
        };
        let scalar = scalar.with_conditions(inverse.domain_conditions().iter().cloned());
        limits.check(vector.iter().chain([&scalar]))?;
        Ok(Self { scalar, vector })
    }

    pub fn components(&self) -> impl Iterator<Item = &Expr> {
        [&self.scalar].into_iter().chain(&self.vector)
    }

    pub fn rotation(&self) -> Rotation {
        Rotation::from_unit_quaternion(&self.scalar, &self.vector)
    }

    pub fn rotate(&self, vector: &Vector3) -> Vector3 {
        self.rotation().apply(vector)
    }

    pub fn inverse(&self) -> Self {
        Self {
            scalar: self.scalar.clone(),
            vector: self.vector.clone().map(neg),
        }
    }

    pub fn compose(&self, rhs: &Self, limits: MechanicsLimits) -> Result<Self, MechanicsError> {
        limits.check(self.components().chain(rhs.components()))?;
        let product = self.rotor()?.geometric_product(&rhs.rotor()?)?;
        let scalar = product.coefficient(0)?;
        let vector = [
            neg(product.coefficient(0b110)?),
            product.coefficient(0b101)?,
            neg(product.coefficient(0b011)?),
        ];
        limits.check(vector.iter().chain([&scalar]))?;
        Ok(Self { scalar, vector })
    }

    fn rotor(&self) -> Result<Multivector, MechanicsError> {
        let [x, y, z] = &self.vector;
        let terms = [
            (0, self.scalar.clone()),
            (0b110, neg(x.clone())),
            (0b101, y.clone()),
            (0b011, neg(z.clone())),
        ];
        Ok(Multivector::from_terms(MetricSignature::G3, terms)?)
    }
}
