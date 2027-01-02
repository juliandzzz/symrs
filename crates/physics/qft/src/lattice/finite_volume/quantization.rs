//! Equal-mass spinless elastic Lüscher blocks at rest and for an axis boost.
//!
//! The matrix is `M − cot(δ_l)`, in a rephased real tesseral basis in which
//! `M_02 = +w_20` (`|Y_lm⟩` rephased by powers of i). We use
//! `w_lm = Z_lm / (γ π^(3/2) q^(l+1))` with the zeta normalization of the
//! parent module. Irrep row degeneracies are removed: these are blocks on
//! copies of the given irrep, not a determinant repeated for each row.
//! Terms through `l = 2` are retained; inelastic channels and exponential
//! corrections to the two-body quantization condition are not included.

use num_rational::BigRational;
use num_traits::One;
use symrs::{Expr, ExprError, pi, sqrt};
use thiserror::Error;

use crate::lattice::constants::discharge_pi_guard;

/// Rest-frame (with g/u parity) or axis-boosted (axis along z) elastic block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ElasticChannel {
    RestA1g,
    RestT1u,
    RestEg,
    RestT2g,
    AxisA1Even,
    AxisA1Odd,
    AxisEOdd,
}

/// Invalid channel label, phase-shift count, or kinematics.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum QuantizationError {
    #[error("unknown elastic lattice channel {0:?}")]
    Channel(String),
    #[error("expected {expected} phase shifts in the partial-wave block, received {actual}")]
    PhaseShiftCount { expected: usize, actual: usize },
    #[error("boost gamma must be at least one")]
    Boost,
    #[error(transparent)]
    Expr(#[from] ExprError),
}

impl std::str::FromStr for ElasticChannel {
    type Err = QuantizationError;

    fn from_str(name: &str) -> Result<Self, Self::Err> {
        Ok(match name {
            "rest_A1g" => Self::RestA1g,
            "rest_T1u" => Self::RestT1u,
            "rest_Eg" => Self::RestEg,
            "rest_T2g" => Self::RestT2g,
            "axis_A1_even" => Self::AxisA1Even,
            "axis_A1_odd" => Self::AxisA1Odd,
            "axis_E_odd" => Self::AxisEOdd,
            _ => return Err(QuantizationError::Channel(name.to_owned())),
        })
    }
}

impl ElasticChannel {
    pub const fn name(self) -> &'static str {
        match self {
            Self::RestA1g => "rest_A1g",
            Self::RestT1u => "rest_T1u",
            Self::RestEg => "rest_Eg",
            Self::RestT2g => "rest_T2g",
            Self::AxisA1Even => "axis_A1_even",
            Self::AxisA1Odd => "axis_A1_odd",
            Self::AxisEOdd => "axis_E_odd",
        }
    }

    pub const fn partial_waves(self) -> &'static [u8] {
        match self {
            Self::RestA1g => &[0],
            Self::RestT1u | Self::AxisA1Odd | Self::AxisEOdd => &[1],
            Self::RestEg | Self::RestT2g => &[2],
            Self::AxisA1Even => &[0, 2],
        }
    }

    /// Project the elastic quantization matrix onto one irrep row. The three
    /// supplied weights are in order `(w_00, w_20, w_40)` in the z-axis frame.
    /// Rest uses the cubic relation of the l=4 components; axial A1 uses m=0.
    pub fn quantization(
        self,
        cot_delta: &[Expr],
        [w00, w20, w40]: &[Expr; 3],
    ) -> Result<QuantizationMatrix, QuantizationError> {
        if cot_delta.len() != self.partial_waves().len() {
            return Err(QuantizationError::PhaseShiftCount {
                expected: self.partial_waves().len(),
                actual: cot_delta.len(),
            });
        }
        // Integrating products of the normalized S, P, D tesseral rows
        // against Y_20 and Y_40 gives these Gaunt coefficients.
        let diagonal = |zeta, offset: usize, extra| {
            Expr::add([
                zeta,
                Expr::mul([Expr::integer(-1), cot_delta[offset].clone()]),
                extra,
            ])
        };
        let zero = Expr::integer(0);
        let sqrt5 = sqrt(Expr::integer(5));
        let (first, mixing) = match self {
            Self::RestA1g | Self::RestT1u => (diagonal(w00.clone(), 0, zero), None),
            Self::RestEg => (diagonal(w00.clone(), 0, scaled(6, 7, w40)), None),
            Self::RestT2g => (diagonal(w00.clone(), 0, scaled(-4, 7, w40)), None),
            Self::AxisA1Odd => (
                diagonal(w00.clone(), 0, Expr::mul([sqrt5, scaled(2, 5, w20)])),
                None,
            ),
            Self::AxisEOdd => (
                diagonal(w00.clone(), 0, Expr::mul([sqrt5, scaled(-1, 5, w20)])),
                None,
            ),
            Self::AxisA1Even => (
                diagonal(w00.clone(), 0, zero),
                Some((
                    w20.clone(),
                    diagonal(
                        w00.clone(),
                        1,
                        Expr::add([Expr::mul([sqrt5, scaled(2, 7, w20)]), scaled(6, 7, w40)]),
                    ),
                )),
            ),
        };
        Ok(QuantizationMatrix {
            channel: self,
            first,
            mixing,
        })
    }
}

/// One- or two-dimensional, real symmetric exact Lüscher quantization block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuantizationMatrix {
    channel: ElasticChannel,
    first: Expr,
    mixing: Option<(Expr, Expr)>,
}

impl QuantizationMatrix {
    pub const fn channel(&self) -> ElasticChannel {
        self.channel
    }

    pub fn rows(&self) -> Vec<Vec<Expr>> {
        match &self.mixing {
            None => vec![vec![self.first.clone()]],
            Some((offdiag, second)) => vec![
                vec![self.first.clone(), offdiag.clone()],
                vec![offdiag.clone(), second.clone()],
            ],
        }
    }

    pub fn determinant(&self) -> Expr {
        match &self.mixing {
            None => self.first.clone(),
            Some((offdiag, second)) => Expr::add([
                Expr::mul([self.first.clone(), second.clone()]),
                Expr::mul([Expr::integer(-1), offdiag.clone(), offdiag.clone()]),
            ]),
        }
    }
}

/// Normalize an exact generalized zeta value or expression to `w_lm`.
pub fn zeta_weight(
    zeta: Expr,
    degree: u8,
    q: Expr,
    gamma: Expr,
) -> Result<Expr, QuantizationError> {
    if gamma.as_rational().is_some_and(|g| g < &BigRational::one()) {
        return Err(QuantizationError::Boost);
    }
    // The fractional power of the exact positive circle constant needs no guard.
    let pi_factor =
        Expr::pow_rational(pi(), BigRational::new((-3).into(), 2.into()))?.without_conditions();
    Ok(discharge_pi_guard(Expr::mul([
        zeta,
        pi_factor,
        Expr::pow(gamma, -1)?,
        Expr::pow(q, -1 - i32::from(degree))?,
    ])))
}

fn scaled(numerator: i32, denominator: i32, weight: &Expr) -> Expr {
    Expr::mul([
        Expr::rational(numerator, denominator).expect("fixed nonzero Gaunt denominator"),
        weight.clone(),
    ])
}

#[cfg(test)]
mod tests {
    use symrs::ExprExt;

    use super::*;

    #[test]
    fn cubic_d_wave_trace_is_five_scalar_weights() {
        let weights = [Expr::symbol("u"), Expr::integer(0), Expr::symbol("v")];
        let cot = Expr::integer(0);
        let row_e = ElasticChannel::RestEg
            .quantization(std::slice::from_ref(&cot), &weights)
            .unwrap()
            .determinant();
        let row_t = ElasticChannel::RestT2g
            .quantization(&[cot], &weights)
            .unwrap()
            .determinant();
        let e = Expr::add([scaled(2, 1, &row_e), scaled(3, 1, &row_t)])
            .expand()
            .unwrap();
        assert_eq!(e, scaled(5, 1, &weights[0]));
    }

    #[test]
    fn axial_d_wave_pole_weights_mix_s_and_d_blocks() {
        let weights = [Expr::integer(0), Expr::integer(1), Expr::integer(0)];
        let block = ElasticChannel::AxisA1Even
            .quantization(&[Expr::integer(0), Expr::integer(0)], &weights)
            .unwrap();
        assert_eq!(block.rows()[0], [Expr::integer(0), Expr::integer(1)]);
        assert_eq!(block.determinant(), Expr::integer(-1));
    }

    #[test]
    fn zeta_weight_uses_one_power_of_q_for_s_wave() {
        let w = zeta_weight(Expr::integer(12), 0, Expr::integer(3), Expr::integer(2)).unwrap();
        assert!(
            (symrs::math::numeric::eval::evaluate_real_binary64(
                &w,
                &std::collections::BTreeMap::new()
            )
            .unwrap()
                - 2.0 / std::f64::consts::PI.powf(1.5))
            .abs()
                < 1e-14
        );
    }
}
