//! Small Wigner rotation matrix elements in the angular-momentum basis.

use num_bigint::BigInt;
use num_rational::BigRational;
use thiserror::Error;

use super::orthogonal_polynomials::{OrthogonalPolynomialError, jacobi_p};
use crate::math::elementary_simplification::exact_trig_value;
use crate::{Expr, ExprError};

/// Invalid angular-momentum indices or an exact expression construction failure.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum WignerError {
    #[error(transparent)]
    Cancelled(#[from] crate::Cancelled),
    #[error("twice the spin must be between 0 and {maximum}, got {twice_j}")]
    InvalidSpin { twice_j: i64, maximum: usize },
    #[error("magnetic projection 2m={twice_m} is incompatible with 2j={twice_j}")]
    InvalidProjection { twice_j: i64, twice_m: i64 },
    #[error(transparent)]
    Polynomial(#[from] OrthogonalPolynomialError),
    #[error(transparent)]
    Expression(#[from] ExprError),
}

/// Returns ⟨j,m′|exp(−i β J_y)|j,m⟩ with doubled integer indices.
/// Both projections must belong to −j, −j+1, …, j.
pub fn wigner_d(
    twice_j: i64,
    twice_m_prime: i64,
    twice_m: i64,
    beta: &Expr,
) -> Result<Expr, WignerError> {
    crate::check_cancelled()?;
    let j2 = usize::try_from(twice_j).map_err(|_| WignerError::InvalidSpin {
        twice_j,
        maximum: i64::MAX as usize,
    })?;
    for projection in [twice_m_prime, twice_m] {
        if !(-twice_j..=twice_j).contains(&projection) || (twice_j ^ projection) & 1 != 0 {
            return Err(WignerError::InvalidProjection {
                twice_j,
                twice_m: projection,
            });
        }
    }
    if beta.is_zero() {
        let diagonal = u8::from(twice_m_prime == twice_m);
        return Ok(
            Expr::integer(diagonal).with_conditions(beta.domain_conditions().iter().cloned())
        );
    }

    // Nonnegative Jacobi indices eliminate all negative half-angle powers.
    // Both half-differences fit j2; their unhalved signed values need not fit i64.
    let a = (twice_m_prime.abs_diff(twice_m) / 2) as usize;
    let b = (twice_m_prime.abs_diff(-twice_m) / 2) as usize;
    let n = (j2 - a - b) / 2;
    let phase = if twice_m_prime > twice_m && !a.is_multiple_of(2) {
        -1
    } else {
        1
    };
    let angle =
        |head, arg: Expr| exact_trig_value(head, &arg).unwrap_or_else(|| Expr::apply(head, [arg]));
    let half = Expr::mul([Expr::rational(1, 2)?, beta.clone()]);
    let mut factors = vec![Expr::integer(phase), normalization(n, a, b)?];
    if a != 0 {
        factors.push(Expr::pow(angle("sin", half.clone()), a)?);
    }
    if b != 0 {
        factors.push(Expr::pow(angle("cos", half), b)?);
    }
    if n != 0 {
        factors.push(jacobi_p(
            n,
            &Expr::integer(a),
            &Expr::integer(b),
            &angle("cos", beta.clone()),
        )?);
    }
    Ok(Expr::mul(factors).with_conditions(beta.domain_conditions().iter().cloned()))
}

// Cancel the common factorials in (n+a+b)! n! / ((n+a)! (n+b)!).
fn normalization(n: usize, a: usize, b: usize) -> Result<Expr, WignerError> {
    let short = a.min(b);
    let long = a.max(b);
    let mut numerator = BigInt::from(1);
    let mut denominator = BigInt::from(1);
    for i in 1..=short {
        crate::check_cancelled()?;
        numerator *= n + long + i;
        denominator *= n + i;
    }
    let square = Expr::rational(numerator, denominator)?;
    Ok(Expr::pow_rational(
        square,
        BigRational::new(1.into(), 2.into()),
    )?)
}

#[cfg(test)]
mod tests {
    use super::{WignerError, jacobi_p, wigner_d};
    use crate::{DomainCondition, ExactConstant, Expr};

    #[test]
    fn spin_half_has_opposite_off_diagonal_phases() {
        let beta = Expr::symbol("beta");
        let half = Expr::mul([Expr::rational(1, 2).unwrap(), beta.clone()]);
        let sin = Expr::apply("sin", [half.clone()]);
        let cos = Expr::apply("cos", [half]);
        assert_eq!(wigner_d(1, 1, 1, &beta).unwrap(), cos);
        assert_eq!(wigner_d(1, -1, -1, &beta).unwrap(), cos);
        assert_eq!(wigner_d(1, -1, 1, &beta).unwrap(), sin);
        assert_eq!(
            wigner_d(1, 1, -1, &beta).unwrap(),
            Expr::mul([Expr::integer(-1), sin])
        );
    }

    #[test]
    fn interior_angles_check_the_jacobi_factor_and_normalization() {
        let pi = Expr::exact_constant(ExactConstant::Pi);
        let pi_over_three = Expr::mul([Expr::rational(1, 3).unwrap(), pi.clone()]);
        assert_eq!(
            wigner_d(3, 1, -1, &pi_over_three).unwrap(),
            Expr::rational(-5, 8).unwrap()
        );
        let right_angle = Expr::mul([Expr::rational(1, 2).unwrap(), pi]);
        let root_two = Expr::pow_rational(
            Expr::integer(2),
            num_rational::BigRational::new(1.into(), 2.into()),
        )
        .unwrap();
        assert_eq!(
            wigner_d(2, 2, 0, &right_angle).unwrap(),
            Expr::mul([Expr::rational(-1, 2).unwrap(), root_two])
        );
    }

    #[test]
    fn zero_and_half_turn_rotations_preserve_selection_rules() {
        let pi = Expr::exact_constant(ExactConstant::Pi);
        for j in [2_i64, 5, 12] {
            for m in (-j..=j).step_by(2) {
                for row in (-j..=j).step_by(2) {
                    let sign = if (j - m) % 4 == 0 { 1 } else { -1 };
                    assert_eq!(
                        wigner_d(j, row, m, &Expr::integer(0)).unwrap(),
                        Expr::integer(i32::from(row == m))
                    );
                    assert_eq!(
                        wigner_d(j, row, m, &pi).unwrap(),
                        Expr::integer(if row == -m { sign } else { 0 })
                    );
                }
            }
        }
        let guard = DomainCondition::NonZero(Expr::symbol("t"));
        let angle = pi.with_domain_condition(guard.clone());
        assert!(
            wigner_d(0, 0, 0, &angle)
                .unwrap()
                .domain_conditions()
                .contains(&guard)
        );
    }

    #[test]
    fn projection_range_and_parity_are_checked_before_arithmetic() {
        let zero = Expr::integer(0);
        for j in [i64::MIN, -1] {
            assert!(matches!(
                wigner_d(j, 0, 0, &zero),
                Err(WignerError::InvalidSpin { .. })
            ));
        }
        for m in [i64::MIN, -4, 1, i64::MAX] {
            assert!(matches!(
                wigner_d(2, 0, m, &zero),
                Err(WignerError::InvalidProjection { .. })
            ));
        }
        #[cfg(target_pointer_width = "64")]
        {
            let angle = Expr::symbol("theta");
            let half = Expr::mul([Expr::rational(1, 2).unwrap(), angle.clone()]);
            let cosine = Expr::apply("cos", [half]);
            assert_eq!(
                wigner_d(i64::MAX, i64::MAX, i64::MAX, &angle).unwrap(),
                Expr::pow(cosine, i64::MAX).unwrap()
            );
        }
    }

    #[test]
    fn high_degree_jacobi_and_wigner_d_exceed_legacy_caps() {
        assert_eq!(
            jacobi_p(
                1025,
                &Expr::integer(0),
                &Expr::integer(0),
                &Expr::integer(1)
            )
            .unwrap(),
            Expr::integer(1)
        );
        let angle = Expr::symbol("a");
        let element = wigner_d(2050, 4, -4, &angle).unwrap();
        assert!(!element.is_zero());
        assert_eq!(
            wigner_d(600, 4, -4, &Expr::integer(0)).unwrap(),
            Expr::integer(0)
        );
        assert_eq!(
            wigner_d(2050, 4, 4, &Expr::integer(0)).unwrap(),
            Expr::integer(1)
        );
    }
}
