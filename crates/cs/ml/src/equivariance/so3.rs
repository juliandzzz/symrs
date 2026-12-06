//! Integer-spin SO(3) intertwiners in the complex spherical basis.

use num_rational::BigRational;
use symrs::{Expr, ExprError};
use symrs_quantum::manybody::angular_momentum::{self, Spin};
use thiserror::Error;

pub use symrs_quantum::manybody::angular_momentum::{AngularError, AngularLimits};

/// The SO(3) irrep of dimension `2ℓ + 1`, with integer degree `ℓ`.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct So3Irrep(u32);

/// The Condon–Shortley basis of a multiplicity-free binary tensor product.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TensorProductBasis {
    left: So3Irrep,
    right: So3Irrep,
    highest: u32,
}

#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum CouplingError {
    #[error("the highest coupled degree exceeds u32::MAX")]
    DegreeOverflow,
    #[error("degree {0} does not occur in the tensor product")]
    MissingChannel(u32),
    #[error("magnetic weight {magnetic} is outside degree {degree}")]
    MagneticWeight { degree: u32, magnetic: i64 },
    #[error(transparent)]
    Angular(#[from] AngularError),
    #[error(transparent)]
    Expression(#[from] ExprError),
}

impl So3Irrep {
    pub const fn new(degree: u32) -> Self {
        Self(degree)
    }

    pub const fn degree(self) -> u32 {
        self.0
    }

    pub const fn dimension(self) -> u64 {
        2 * self.0 as u64 + 1
    }

    fn spin(self) -> Spin {
        Spin::new(2 * i64::from(self.0)).expect("integer SO(3) degree gives a nonnegative spin")
    }

    fn contains_weight(self, magnetic: i64) -> bool {
        magnetic.unsigned_abs() <= u64::from(self.0)
    }
}

impl TensorProductBasis {
    pub fn new(left: So3Irrep, right: So3Irrep) -> Result<Self, CouplingError> {
        let highest = left
            .0
            .checked_add(right.0)
            .ok_or(CouplingError::DegreeOverflow)?;
        Ok(Self {
            left,
            right,
            highest,
        })
    }

    /// Each degree from |left − right| to left + right occurs exactly once.
    pub fn channels(self) -> impl Iterator<Item = So3Irrep> {
        (self.left.0.abs_diff(self.right.0)..=self.highest).map(So3Irrep)
    }

    /// Expand |output, magnetic⟩ in the uncoupled basis, returning
    /// nonzero ([left weight, right weight], Clebsch–Gordan coefficient) pairs
    /// in ascending left-weight order. The angular limits apply per coefficient.
    pub fn coupled_state(
        self,
        output: So3Irrep,
        magnetic: i64,
        limits: AngularLimits,
    ) -> Result<Vec<([i64; 2], Expr)>, CouplingError> {
        if !(self.left.0.abs_diff(self.right.0)..=self.highest).contains(&output.0) {
            return Err(CouplingError::MissingChannel(output.0));
        }
        if !output.contains_weight(magnetic) {
            return Err(CouplingError::MagneticWeight {
                degree: output.0,
                magnetic,
            });
        }
        let [left, right] = [self.left, self.right].map(|irrep| i64::from(irrep.0));
        let spins = [self.left, self.right, output].map(So3Irrep::spin);
        let mut state = Vec::new();
        for m_left in (-left).max(magnetic - right)..=left.min(magnetic + right) {
            let m_right = magnetic - m_left;
            let value = angular_momentum::clebsch_gordan(
                spins,
                [m_left, m_right, magnetic].map(|m| 2 * m),
                limits,
            )?;
            if !value.is_zero() {
                state.push(([m_left, m_right], value));
            }
        }
        Ok(state)
    }
}

/// The Condon–Shortley invariant three-leg tensor. Magnetic weights are
/// ordinary integer weights (not doubled); an inadmissible entry is zero.
pub fn wigner_3j(
    irreps: [So3Irrep; 3],
    magnetic: [i64; 3],
    limits: AngularLimits,
) -> Result<Expr, AngularError> {
    if irreps
        .into_iter()
        .zip(magnetic)
        .any(|(irrep, m)| !irrep.contains_weight(m))
    {
        return Ok(Expr::integer(0));
    }
    angular_momentum::wigner_3j(irreps.map(So3Irrep::spin), magnetic.map(|m| 2 * m), limits)
}

/// The Wigner 6j symbol of two rows of integer-spin irreps.
pub fn wigner_6j(rows: [[So3Irrep; 3]; 2], limits: AngularLimits) -> Result<Expr, AngularError> {
    angular_momentum::wigner_6j(rows.map(|row| row.map(So3Irrep::spin)), limits)
}

/// Overlap between ((a ⊗ b) → e) ⊗ c → j and a ⊗ ((b ⊗ c) → f) → j.
/// An inadmissible coupling has zero overlap. The answer is independent
/// of the magnetic weight in the final irrep.
pub fn recoupling_coefficient(
    [a, b, c]: [So3Irrep; 3],
    [e, f]: [So3Irrep; 2],
    j: So3Irrep,
    limits: AngularLimits,
) -> Result<Expr, CouplingError> {
    let symbol = wigner_6j([[a, b, e], [c, j, f]], limits)?;
    if symbol.is_zero() {
        return Ok(symbol);
    }
    let parity = (a.0 ^ b.0 ^ c.0 ^ j.0) & 1;
    let norm = u128::from(e.dimension()) * u128::from(f.dimension());
    let norm = Expr::pow_rational(Expr::integer(norm), BigRational::new(1.into(), 2.into()))?;
    Ok(Expr::mul([
        Expr::integer(1 - 2 * i64::from(parity)),
        norm,
        symbol,
    ]))
}
