//! Differential identities for real primary powers and Sylvester solves.

use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive};
use symrs::Expr;

use super::{MatrixCalcError, MatrixExpr, Op};

impl MatrixExpr {
    pub(super) fn power_requires_guard(&self, exponent: &Expr) -> bool {
        match exponent.as_rational() {
            Some(p) if p.is_integer() => p.is_negative(),
            Some(p) if p.is_positive() => !self.spectral_psd(),
            _ => !self.spectral_pd(),
        }
    }

    pub(super) fn power_differential(
        &self,
        base: &MatrixExpr,
        exponent: &Expr,
        direction: &MatrixExpr,
    ) -> Result<MatrixExpr, MatrixCalcError> {
        self.apply_power_diff(base, exponent, direction, false)
    }

    pub(super) fn power_adjoint(
        &self,
        base: &MatrixExpr,
        exponent: &Expr,
        seed: &MatrixExpr,
    ) -> Result<MatrixExpr, MatrixCalcError> {
        self.apply_power_diff(base, exponent, seed, true)
    }

    /// The trace derivative does not need a Sylvester solve, even for an arbitrary
    /// exact rational exponent, because only the diagonal spectral derivative remains.
    pub(super) fn power_trace_slope(&self, exponent: &Expr) -> Option<MatrixExpr> {
        let p = exponent.as_rational()?;
        if p == &BigRational::from_integer(0.into()) {
            return Some(MatrixExpr::zero(self.shape()));
        }
        let next = Expr::from_rational(p - BigRational::one()).expect("canonical exact exponent");
        Some(
            self.matrix_power(next)
                .expect("square spectral operand")
                .scale(exponent.clone()),
        )
    }

    fn apply_power_diff(
        &self,
        base: &MatrixExpr,
        exponent: &Expr,
        direction: &MatrixExpr,
        adjoint: bool,
    ) -> Result<MatrixExpr, MatrixCalcError> {
        let Some(p) = exponent.as_rational() else {
            return Err(MatrixCalcError::UnsupportedMatrixDerivative);
        };
        let n = p
            .numer()
            .to_i64()
            .ok_or(MatrixCalcError::UnsupportedMatrixDerivative)?;
        let base = if adjoint {
            base.transpose()
        } else {
            base.clone()
        };
        if p.is_integer() && n.unsigned_abs() <= 64 {
            if n >= 0 {
                return Ok(Self::integer_differential(&base, n, direction));
            }
            let inv = base.inverse()?;
            let dinv = inv
                .mul_unchecked(direction)
                .mul_unchecked(&inv)
                .scale(Expr::integer(-1));
            return Ok(Self::integer_differential(&inv, -n, &dinv));
        }
        if p.denom() == &2.into() && n.unsigned_abs() <= 63 {
            let root = base.matrix_power(Expr::rational(1, 2).expect("nonzero denominator"))?;
            let intermediate = if n > 0 { root } else { root.inverse()? };
            if adjoint {
                let g = Self::integer_differential(&intermediate, n.abs(), direction);
                if n > 0 {
                    return Ok(intermediate.sylvester_unchecked(&g));
                }
                let moved = intermediate
                    .mul_unchecked(&g)
                    .mul_unchecked(&intermediate)
                    .scale(Expr::integer(-1));
                return Ok(base
                    .matrix_power(Expr::rational(1, 2).expect("nonzero denominator"))?
                    .sylvester_unchecked(&moved));
            }
            let actual_root = if n == 1 {
                self.clone()
            } else {
                base.matrix_power(Expr::rational(1, 2).expect("nonzero denominator"))?
            };
            let tangent = actual_root.sylvester_unchecked(direction);
            let tangent = if n > 0 {
                tangent
            } else {
                intermediate
                    .mul_unchecked(&tangent)
                    .mul_unchecked(&intermediate)
                    .scale(Expr::integer(-1))
            };
            return Ok(Self::integer_differential(&intermediate, n.abs(), &tangent));
        }
        Err(MatrixCalcError::UnsupportedMatrixDerivative)
    }

    fn integer_differential(base: &MatrixExpr, n: i64, direction: &MatrixExpr) -> MatrixExpr {
        (0..n)
            .map(|k| {
                let side = |power| {
                    if power == 0 {
                        MatrixExpr::identity(base.shape().rows.clone())
                    } else if power == 1 {
                        base.clone()
                    } else {
                        MatrixExpr::node(
                            base.shape().clone(),
                            Op::MatrixPower(base.clone(), Expr::integer(power)),
                        )
                    }
                };
                let middle = if k == 0 {
                    direction.clone()
                } else {
                    side(k).mul_unchecked(direction)
                };
                if n - 1 == k {
                    middle
                } else {
                    middle.mul_unchecked(&side(n - 1 - k))
                }
            })
            .reduce(|a, b| a.add_unchecked(&b))
            .unwrap_or_else(|| MatrixExpr::zero(base.shape()))
    }
}
