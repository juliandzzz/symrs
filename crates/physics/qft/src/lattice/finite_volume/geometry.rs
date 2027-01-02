use std::f64::consts::PI;

use super::FiniteVolumeError;

pub(super) struct Frame {
    gamma: f64,
    direction: [f64; 3],
    parity: [i32; 3],
}

impl Frame {
    pub(super) fn new(momentum: [i32; 3], gamma: f64) -> Result<Self, FiniteVolumeError> {
        let rest = momentum == [0; 3];
        if !(1.0..=2.0).contains(&gamma) || (rest && gamma != 1.0) {
            return Err(FiniteVolumeError::Boost);
        }
        let mut direction = momentum.map(f64::from);
        if !rest {
            let length = norm_squared(direction).sqrt();
            direction = direction.map(|x| x / length);
        }
        Ok(Self {
            gamma,
            direction,
            parity: momentum.map(|d| d.rem_euclid(2)),
        })
    }

    pub(super) fn gamma(&self) -> f64 {
        self.gamma
    }

    pub(super) fn at_rest(&self) -> bool {
        self.direction == [0.0; 3]
    }

    pub(super) fn direct(&self, n: [i32; 3]) -> [f64; 3] {
        // Removing the integer part of d/2 only reindexes the direct lattice.
        let point = std::array::from_fn(|i| f64::from(n[i]) - 0.5 * f64::from(self.parity[i]));
        self.dilate(point, self.gamma.recip())
    }

    pub(super) fn reciprocal(&self, k: [i32; 3]) -> ([f64; 3], f64) {
        let phase = self
            .parity
            .into_iter()
            .zip(k)
            .map(|(d, k)| d * k)
            .sum::<i32>();
        let sign = if phase % 2 == 0 { 1.0 } else { -1.0 };
        (self.dilate(k.map(f64::from), self.gamma), sign)
    }

    fn dilate(&self, vector: [f64; 3], scale: f64) -> [f64; 3] {
        let correction = (scale - 1.0) * dot(self.direction, vector);
        std::array::from_fn(|i| self.direction[i].mul_add(correction, vector[i]))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Harmonic {
    Scalar,
    Xy,
    Yz,
    Axial,
    Xz,
    XxMinusYy,
    AxialRankFour,
}

impl Harmonic {
    pub(super) fn new(l: i32, m: i32) -> Result<Self, FiniteVolumeError> {
        match (l, m) {
            (0, 0) => Ok(Self::Scalar),
            (2, -2) => Ok(Self::Xy),
            (2, -1) => Ok(Self::Yz),
            (2, 0) => Ok(Self::Axial),
            (2, 1) => Ok(Self::Xz),
            (2, 2) => Ok(Self::XxMinusYy),
            (4, 0) => Ok(Self::AxialRankFour),
            _ => Err(FiniteVolumeError::Harmonic),
        }
    }

    pub(super) fn degree(self) -> i32 {
        match self {
            Self::Scalar => 0,
            Self::AxialRankFour => 4,
            _ => 2,
        }
    }

    pub(super) fn value(self, [x, y, z]: [f64; 3]) -> f64 {
        match self {
            Self::Scalar => (4.0 * PI).sqrt().recip(),
            Self::Xy => (15.0 / (4.0 * PI)).sqrt() * x * y,
            Self::Yz => (15.0 / (4.0 * PI)).sqrt() * y * z,
            Self::Axial => (5.0 / (16.0 * PI)).sqrt() * (2.0 * z * z - x * x - y * y),
            Self::Xz => (15.0 / (4.0 * PI)).sqrt() * x * z,
            Self::XxMinusYy => (15.0 / (16.0 * PI)).sqrt() * (x * x - y * y),
            Self::AxialRankFour => {
                let r2 = norm_squared([x, y, z]);
                let z2 = z * z;
                3.0 / (8.0 * (4.0 * PI).sqrt()) * (35.0 * z2 * z2 - 30.0 * z2 * r2 + 3.0 * r2 * r2)
            }
        }
    }

    pub(super) fn envelope(self, radius_squared: f64) -> f64 {
        // The spherical-harmonic addition theorem bounds each component.
        match self {
            Self::Scalar => self.value([0.0; 3]),
            Self::AxialRankFour => 3.0 / (4.0 * PI).sqrt() * radius_squared.powi(2),
            _ => (5.0 / (4.0 * PI)).sqrt() * radius_squared,
        }
    }
}

pub(super) fn norm_squared(vector: [f64; 3]) -> f64 {
    dot(vector, vector)
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0].mul_add(b[0], a[1].mul_add(b[1], a[2] * b[2]))
}
