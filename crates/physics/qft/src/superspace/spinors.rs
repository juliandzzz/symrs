//! Lorentz and Weyl-spinor index conventions and exact invariant tensors.

use super::Gaussian;

/// A spacetime index in the metric `diag(1, −1, −1, −1)`.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[repr(u8)]
pub enum LorentzIndex {
    Time,
    X,
    Y,
    Z,
}

/// A value of an undotted or dotted Weyl spinor index.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[repr(u8)]
pub enum SpinorIndex {
    One,
    Two,
}

impl LorentzIndex {
    pub const ALL: [Self; 4] = [Self::Time, Self::X, Self::Y, Self::Z];

    pub(super) const fn slot(self) -> usize {
        self as usize
    }
}

impl SpinorIndex {
    pub const ALL: [Self; 2] = [Self::One, Self::Two];

    pub(super) const fn slot(self) -> usize {
        self as usize
    }
}

/// The antisymmetric spinor metric with `ε^12 = +1`, for either kind of index.
pub const fn epsilon_upper(first: SpinorIndex, second: SpinorIndex) -> i8 {
    match (first, second) {
        (SpinorIndex::One, SpinorIndex::Two) => 1,
        (SpinorIndex::Two, SpinorIndex::One) => -1,
        _ => 0,
    }
}

/// The inverse antisymmetric spinor metric, with `ε_12 = −1`.
pub const fn epsilon_lower(first: SpinorIndex, second: SpinorIndex) -> i8 {
    -epsilon_upper(first, second)
}

/// Entry of `σ^μ_αdotα = (I, σ_x, σ_y, σ_z)`.
pub fn sigma(mu: LorentzIndex, alpha: SpinorIndex, dot: SpinorIndex) -> Gaussian {
    use LorentzIndex::{Time, X, Y, Z};
    use SpinorIndex::{One, Two};

    match (mu, alpha, dot) {
        (Time, One, One) | (Time, Two, Two) | (X, One, Two) | (X, Two, One) | (Z, One, One) => {
            Gaussian::one()
        }
        (Z, Two, Two) => Gaussian::from_integer(-1),
        (Y, One, Two) => -Gaussian::imaginary_unit(),
        (Y, Two, One) => Gaussian::imaginary_unit(),
        _ => Gaussian::zero(),
    }
}

/// Entry of `σ̄^μdotαα = (I, −σ_x, −σ_y, −σ_z)`, row `dot`, column `alpha`.
pub fn bar_sigma(mu: LorentzIndex, dot: SpinorIndex, alpha: SpinorIndex) -> Gaussian {
    let entry = sigma(mu, dot, alpha);
    if mu == LorentzIndex::Time {
        entry
    } else {
        -entry
    }
}
