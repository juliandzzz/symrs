//! Fundamental and adjoint invariants with a common trace normalization.

use num_bigint::BigInt;
use symrs_core::Expr;
use thiserror::Error;

use super::t_f;

/// Classical gauge group in its defining representation.
///
/// Each variant carries the dimension `N` of that representation, not the rank.
/// All generators are Hermitian with `Tr(Tᵃ Tᵇ) = δᵃᵇ/2`. In particular, `Sp(N)`
/// denotes the compact symplectic group on an even-dimensional space. Symbolic
/// dimensions are permitted and are assumed to satisfy the variant’s constraints.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GaugeGroup {
    /// Special unitary group, `N >= 2`.
    Su(Expr),
    /// Special orthogonal group, `N >= 2`.
    So(Expr),
    /// Compact symplectic group, even `N >= 2`.
    Sp(Expr),
}

/// Invalid concrete dimension passed to explicit-group color contraction.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
#[error("invalid defining dimension for {0:?}")]
pub struct GaugeGroupError(pub GaugeGroup);

impl GaugeGroup {
    /// Returns the dimension of the defining representation.
    pub fn dim_fund(&self) -> Expr {
        match self {
            Self::Su(n) | Self::So(n) | Self::Sp(n) => n.clone(),
        }
    }

    /// Returns the dimension of the adjoint representation.
    pub fn dim_adj(&self) -> Expr {
        let n = self.dim_fund();
        match self {
            Self::Su(_) => Expr::add([Expr::mul([n.clone(), n]), Expr::integer(-1)]),
            Self::So(_) => Expr::mul([t_f(), n.clone(), Expr::add([n, Expr::integer(-1)])]),
            Self::Sp(_) => Expr::mul([t_f(), n.clone(), Expr::add([n, Expr::integer(1)])]),
        }
    }

    /// Returns the fundamental Dynkin index `T_F = 1/2`.
    pub fn t_f(&self) -> Expr {
        t_f()
    }

    /// Returns the fundamental Casimir, `T_F dim(adj) / dim(fund)`.
    ///
    /// # Panics
    ///
    /// Panics for an invalid `SU(0)` dimension.
    pub fn c_f(&self) -> Expr {
        let n = self.dim_fund();
        match self {
            Self::Su(_) => Expr::mul([
                t_f(),
                self.dim_adj(),
                Expr::pow(n, -1).expect("SU dimension must be nonzero"),
            ]),
            Self::So(_) => Expr::mul([quarter(), Expr::add([n, Expr::integer(-1)])]),
            Self::Sp(_) => Expr::mul([quarter(), Expr::add([n, Expr::integer(1)])]),
        }
    }

    /// Returns the adjoint Casimir in the defining trace normalization.
    ///
    /// The double commutator gives `C_A Tᵇ = 2(C_F Tᵇ − Σₐ Tᵃ Tᵇ Tᵃ)`.
    /// Completeness makes the sandwich coefficient `−1/(2N)`, `+1/4`, or
    /// `−1/4` for SU, SO, or Sp, respectively.
    pub fn c_a(&self) -> Expr {
        let n = self.dim_fund();
        match self {
            Self::Su(_) => n,
            Self::So(_) => Expr::mul([t_f(), Expr::add([n, Expr::integer(-2)])]),
            Self::Sp(_) => Expr::mul([t_f(), Expr::add([n, Expr::integer(2)])]),
        }
    }

    pub(super) fn validate(&self) -> Result<(), GaugeGroupError> {
        if let Some(n) = self.dim_fund().as_rational()
            && (!n.is_integer()
                || n.numer() < &BigInt::from(2)
                || (matches!(self, Self::Sp(_)) && n.numer().bit(0)))
        {
            return Err(GaugeGroupError(self.clone()));
        }
        Ok(())
    }
}

pub(super) fn quarter() -> Expr {
    Expr::rational(1, 4).expect("one quarter is a valid rational")
}
