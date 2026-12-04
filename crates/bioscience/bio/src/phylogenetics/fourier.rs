use symrs::{Expr, ExprError, int};
use thiserror::Error;

/// In the four-state models A,C,G,T encode 00,01,10,11, respectively.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GroupModel {
    Cfn,
    Jc69,
    K80,
    K3p,
}

#[derive(Debug, Error)]
pub enum FourierError {
    #[error("array length must be a power of the model alphabet size")]
    InvalidLength,
    #[error("Fourier index exceeds the alphabet")]
    InvalidCharacter,
    #[error(transparent)]
    Expression(#[from] ExprError),
}

impl GroupModel {
    pub fn states(self) -> u8 {
        if self == Self::Cfn { 2 } else { 4 }
    }

    /// Walsh characters of (Z/2)^d, tensorized over leaf coordinates.
    pub fn forward(self, probabilities: &[Expr]) -> Result<Vec<Expr>, FourierError> {
        let n = probabilities.len();
        if !n.is_power_of_two() || (self.states() == 4 && !n.trailing_zeros().is_multiple_of(2)) {
            return Err(FourierError::InvalidLength);
        }
        let mut values = probabilities.to_vec();
        let mut stride = 1;
        while stride < n {
            for block in values.chunks_exact_mut(2 * stride) {
                let (lo, hi) = block.split_at_mut(stride);
                for (u, v) in lo.iter_mut().zip(hi.iter_mut()) {
                    let diff = &*u - &*v;
                    *u = &*u + &*v;
                    *v = diff;
                }
            }
            stride *= 2;
        }
        Ok(values)
    }

    pub fn inverse(self, coordinates: &[Expr]) -> Result<Vec<Expr>, FourierError> {
        let values = self.forward(coordinates)?;
        let scale = Expr::integer(values.len()).pow_i64(-1)?;
        Ok(values.into_iter().map(|x| x * &scale).collect())
    }

    pub(super) fn edge_factor(self, edge: usize, k: u8) -> Expr {
        if k == 0 {
            return int(1);
        }
        let class = match self {
            Self::Cfn | Self::Jc69 => 1,
            Self::K80 => {
                if k == 1 {
                    1
                } else {
                    2
                }
            }
            Self::K3p => k,
        };
        Expr::symbol(format!("e{edge}_{class}"))
    }
}
