//! Matrix Lax compatibility in continuous space or on a one-dimensional lattice.

use symrs_core::{ExactConstant, Expr, ExprError};
use thiserror::Error;

use crate::symbolic::{integer, normalize, ratio};

/// A row-major square matrix of exact symbolic expressions.
pub type Matrix<const N: usize> = [[Expr; N]; N];

/// Failure of a caller-supplied derivative or of the subsequent symbolic reduction.
#[derive(Debug, Error)]
pub enum CurvatureError<E> {
    #[error("{0}")]
    Derivative(E),
    #[error(transparent)]
    Normalization(#[from] crate::NormalizationError),
}

/// A spatial matrix `U` and time matrix `V` acting on the same auxiliary vector.
#[derive(Clone, Debug)]
pub struct LaxPair<const N: usize> {
    pub space: Matrix<N>,
    pub time: Matrix<N>,
}

impl<const N: usize> LaxPair<N> {
    /// Returns `U_t - V_x + U V - V U` for `ψ_x = U ψ`, `ψ_t = V ψ`.
    ///
    /// The caller supplies the total derivatives, including any evolution laws
    /// to impose. Entries are simplified symbolically on their source domains;
    /// a nonzero expression may still simplify to zero by other identities.
    ///
    /// # Errors
    /// Propagates errors from either derivative or from symbolic normalization.
    pub fn residual<E>(
        &self,
        mut dx: impl FnMut(&Expr) -> Result<Expr, E>,
        mut dt: impl FnMut(&Expr) -> Result<Expr, E>,
    ) -> Result<Matrix<N>, CurvatureError<E>> {
        self.compatibility(&self.time, |u, v| Ok(dt(u)? - dx(v)?))
    }

    /// Returns `U̇_n - V_{n+1} U_n + U_n V_n` for `ψ_{n+1} = U_n ψ_n`,
    /// `ψ̇_n = V_n ψ_n`. `next_time` is `V_{n+1}`; no space derivative is used.
    /// Entries are simplified symbolically on their source domains.
    ///
    /// # Errors
    /// Propagates errors from the time derivative or from symbolic normalization.
    pub fn lattice_residual<E>(
        &self,
        next_time: &Matrix<N>,
        mut dt: impl FnMut(&Expr) -> Result<Expr, E>,
    ) -> Result<Matrix<N>, CurvatureError<E>> {
        self.compatibility(next_time, |u, _| dt(u))
    }

    fn compatibility<E>(
        &self,
        target_time: &Matrix<N>,
        mut differential: impl FnMut(&Expr, &Expr) -> Result<Expr, E>,
    ) -> Result<Matrix<N>, CurvatureError<E>> {
        let mut residual = self.space.clone();
        for (i, row) in residual.iter_mut().enumerate() {
            for (j, entry) in row.iter_mut().enumerate() {
                let derivative =
                    differential(entry, &self.time[i][j]).map_err(CurvatureError::Derivative)?;
                let products = (0..N).map(|k| {
                    &self.space[i][k] * &self.time[k][j] - &target_time[i][k] * &self.space[k][j]
                });
                *entry = normalize(&Expr::add(std::iter::once(derivative).chain(products)))?;
            }
        }
        Ok(residual)
    }
}

/// Constructs the AKNS pair for the coupled nonlinear Schrödinger flow.
///
/// Uses `U = [[z, q], [r, -z]]` with constant spectral parameter `z`. The
/// off-diagonal residuals are `q_t - i(q_xx - 2q²r)` and
/// `r_t + i(r_xx - 2qr²)`. Taking `r = -conj(q)` gives focusing NLS
/// `i q_t + q_xx + 2|q|² q = 0`; `r = conj(q)` gives the defocusing sign.
/// The supplied `q_x` and `r_x` must be the spatial derivatives of `q` and `r`.
pub fn nls_lax_pair(z: &Expr, q: &Expr, r: &Expr, q_x: &Expr, r_x: &Expr) -> LaxPair<2> {
    let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
    LaxPair {
        space: traceless(z.clone(), q.clone(), r.clone()),
        time: traceless(
            &i * (2 * z * z - q * r),
            &i * (2 * z * q + q_x),
            &i * (2 * z * r - r_x),
        ),
    }
}

/// Constructs the defocusing mKdV pair for `u_t + u_xxx - 6u²u_x = 0`.
///
/// `z` is constant and `u_x`, `u_xx` are the indicated spatial derivatives.
pub fn mkdv_lax_pair(z: &Expr, u: &Expr, u_x: &Expr, u_xx: &Expr) -> LaxPair<2> {
    let even = -4 * z * z * u - u_xx + 2 * u * u * u;
    let odd = 2 * z * u_x;
    LaxPair {
        space: traceless(z.clone(), u.clone(), u.clone()),
        time: traceless(-4 * z * z * z + 2 * z * u * u, &even - &odd, even + odd),
    }
}

/// Constructs the sine-Gordon pair for `u_xt = sin(u)` in light-cone coordinates.
///
/// `z` is a nonzero constant spectral parameter and `u_x` is the spatial
/// derivative of `u`. The nonzero condition is retained for symbolic `z`.
///
/// # Errors
/// Returns [`ExprError::UndefinedZeroPower`] for an exactly zero `z`.
pub fn sine_gordon_lax_pair(z: &Expr, u: &Expr, u_x: &Expr) -> Result<LaxPair<2>, ExprError> {
    let scale = ratio(1, 4).div(z)?;
    let sine = &scale * Expr::apply("sin", [u.clone()]);
    let cosine = scale * Expr::apply("cos", [u.clone()]);
    let half_x = ratio(1, 2) * u_x;
    Ok(LaxPair {
        space: traceless(z.clone(), -&half_x, half_x),
        time: traceless(cosine, sine.clone(), sine),
    })
}

/// Constructs the semidiscrete Toda pair at site `n`.
///
/// Here `p_n = q̇_n` and `c_n = exp(q_n - q_{n+1})`. The arguments are the
/// constant spectral parameter `z`, momenta `p_n`, `p_{n-1}` and incoming bond
/// `c_{n-1}`. Compatibility gives `ṗ_n = c_{n-1} - c_n` and
/// `ċ_{n-1} = c_{n-1}(p_{n-1} - p_n)`. Use [`toda_time_matrix`] with
/// `p_n`, `c_n` to construct the required `V_{n+1}`.
pub fn toda_lax_pair(
    z: &Expr,
    momentum: &Expr,
    previous_momentum: &Expr,
    incoming_bond: &Expr,
) -> LaxPair<2> {
    LaxPair {
        space: [[z - momentum, -incoming_bond], [integer(1), integer(0)]],
        time: toda_time_matrix(z, previous_momentum, incoming_bond),
    }
}

/// Constructs the Toda time matrix `V_n` from `z`, `p_{n-1}` and `c_{n-1}`.
pub fn toda_time_matrix(z: &Expr, previous_momentum: &Expr, incoming_bond: &Expr) -> Matrix<2> {
    [
        [integer(0), incoming_bond.clone()],
        [integer(-1), z - previous_momentum],
    ]
}

fn traceless(a: Expr, b: Expr, c: Expr) -> Matrix<2> {
    [[a.clone(), b], [c, -a]]
}

#[cfg(test)]
mod tests {
    use symrs::math::DifferentiationError;
    use symrs_core::{DomainCondition, ExactConstant, Expr, ExprError, Symbol, sym};

    use super::{
        CurvatureError, LaxPair, Matrix, mkdv_lax_pair, nls_lax_pair, sine_gordon_lax_pair,
        toda_lax_pair, toda_time_matrix,
    };
    use crate::integrable_pde::{EvolutionJet, IntegrableError};
    use crate::symbolic::{diff, integer, is_zero, ratio};

    #[test]
    fn continuous_curvature_differentiates_and_multiplies_in_order()
    -> Result<(), CurvatureError<DifferentiationError>> {
        let x = Symbol::new("x");
        let t = Symbol::new("t");
        let (zero, one) = (integer(0), integer(1));
        let pair = LaxPair {
            space: [
                [sym("t"), one.clone(), zero.clone()],
                [zero.clone(), zero.clone(), zero.clone()],
                [zero.clone(), zero.clone(), zero.clone()],
            ],
            time: [
                [2 * sym("x"), zero.clone(), zero.clone()],
                [zero.clone(), zero.clone(), one.clone()],
                [zero.clone(), zero.clone(), zero.clone()],
            ],
        };
        let residual = pair.residual(|entry| diff(entry, &x), |entry| diff(entry, &t))?;
        assert_matrix_eq(
            &residual,
            &[
                [integer(-1), -2 * sym("x"), one],
                [zero.clone(), zero.clone(), zero.clone()],
                [zero.clone(), zero.clone(), zero],
            ],
        );
        Ok(())
    }

    #[test]
    fn residuals_propagate_differentiation_errors() {
        let pair = LaxPair {
            space: [[integer(0)]],
            time: [[integer(0)]],
        };
        assert!(matches!(
            pair.residual(|_| Err("dx"), |_| Ok(integer(0))),
            Err(CurvatureError::Derivative("dx"))
        ));
        assert!(matches!(
            pair.residual(|_| Ok(integer(0)), |_| Err("dt")),
            Err(CurvatureError::Derivative("dt"))
        ));
        assert!(matches!(
            pair.lattice_residual(&pair.time, |_| Err("dt")),
            Err(CurvatureError::Derivative("dt"))
        ));
    }

    #[test]
    fn nls_compatibility_imposes_both_coupled_equations()
    -> Result<(), CurvatureError<IntegrableError>> {
        let z = sym("z");
        let (q, r) = (EvolutionJet::new("q"), EvolutionJet::new("r"));
        let (q0, r0) = (q.at(0), r.at(0));
        let pair = nls_lax_pair(&z, &q0, &r0, &q.at(1), &r.at(1));
        let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
        let q_rhs = &i * (q.at(2) - 2 * &q0 * &q0 * &r0);
        let r_rhs = -&i * (r.at(2) - 2 * &q0 * &r0 * &r0);
        let residual = |q_t: &Expr, r_t: &Expr| {
            pair.residual(
                |entry| Ok::<_, IntegrableError>(q.dx(entry)? + r.dx(entry)?),
                |entry| Ok(q.dt(entry, q_t)? + r.dt(entry, r_t)?),
            )
        };
        for row in residual(&q_rhs, &r_rhs)? {
            for entry in row {
                assert!(is_zero(&entry)?, "nonzero NLS curvature: {entry}");
            }
        }
        let q_t = sym("q_t");
        let r_t = sym("r_t");
        assert_matrix_eq(
            &residual(&q_t, &r_t)?,
            &[[integer(0), q_t - q_rhs], [r_t - r_rhs, integer(0)]],
        );
        Ok(())
    }

    #[test]
    fn mkdv_compatibility_has_the_defocusing_sign() -> Result<(), CurvatureError<IntegrableError>> {
        let u = EvolutionJet::new("u");
        let (u0, ux) = (u.at(0), u.at(1));
        let pair = mkdv_lax_pair(&sym("z"), &u0, &ux, &u.at(2));
        let nonlinearity = 6 * &u0 * &u0 * &ux;
        let rhs = -u.at(3) + &nonlinearity;
        let residual = |u_t: &Expr| pair.residual(|entry| u.dx(entry), |entry| u.dt(entry, u_t));
        assert_matrix_eq(&residual(&rhs)?, &zero_matrix());
        let wrong_sign_rhs = -u.at(3) - &nonlinearity;
        let defect = -2 * nonlinearity;
        assert_matrix_eq(
            &residual(&wrong_sign_rhs)?,
            &[[integer(0), defect.clone()], [defect, integer(0)]],
        );
        Ok(())
    }

    #[test]
    fn sine_gordon_compatibility_and_spectral_domain() -> Result<(), Box<dyn std::error::Error>> {
        let (z, u, ux) = (sym("z"), sym("u"), sym("u_x"));
        let (u_symbol, ux_symbol) = (Symbol::new("u"), Symbol::new("u_x"));
        let pair = sine_gordon_lax_pair(&z, &u, &ux)?;
        let sine = Expr::apply("sin", [u.clone()]);
        let residual = |mixed: &Expr| {
            pair.residual(
                |entry| Ok::<_, DifferentiationError>(diff(entry, &u_symbol)? * &ux),
                |entry| Ok(diff(entry, &ux_symbol)? * mixed),
            )
        };
        let curvature = residual(&sine)?;
        assert_matrix_eq(&curvature, &zero_matrix());
        assert!(
            curvature[0][1]
                .domain_conditions()
                .contains(&DomainCondition::NonZero(z))
        );
        let half_defect = ratio(1, 2) * (sym("u_xt") - &sine);
        assert_matrix_eq(
            &residual(&sym("u_xt"))?,
            &[[integer(0), -&half_defect], [half_defect, integer(0)]],
        );
        assert!(matches!(
            sine_gordon_lax_pair(&integer(0), &u, &ux),
            Err(ExprError::UndefinedZeroPower)
        ));
        Ok(())
    }

    #[test]
    fn toda_curvature_uses_shifted_time_and_exponential_bonds()
    -> Result<(), CurvatureError<DifferentiationError>> {
        let (z, p_previous, p) = (sym("z"), sym("p_previous"), sym("p"));
        let (q_previous, q, q_next) = (sym("q_previous"), sym("q"), sym("q_next"));
        let incoming_bond = Expr::apply("exp", [&q_previous - &q]);
        let outgoing_bond = Expr::apply("exp", [&q - &q_next]);
        let pair = toda_lax_pair(&z, &p, &p_previous, &incoming_bond);
        let next_time = toda_time_matrix(&z, &p, &outgoing_bond);
        let force = &incoming_bond - &outgoing_bond;
        let dt = |entry: &Expr| -> Result<Expr, DifferentiationError> {
            Ok(diff(entry, &Symbol::new("q_previous"))? * &p_previous
                + diff(entry, &Symbol::new("q"))? * &p
                + diff(entry, &Symbol::new("p"))? * &force)
        };
        assert_matrix_eq(&pair.lattice_residual(&next_time, dt)?, &zero_matrix());
        let unshifted = pair.lattice_residual(&pair.time, dt)?;
        assert!(is_zero(&(&unshifted[0][0] + &force))?);
        assert!(
            !is_zero(&unshifted[0][0])?,
            "unshifted Toda time matrix passed"
        );
        Ok(())
    }

    fn zero_matrix() -> Matrix<2> {
        std::array::from_fn(|_| std::array::from_fn(|_| integer(0)))
    }

    fn assert_matrix_eq<const N: usize>(actual: &Matrix<N>, expected: &Matrix<N>) {
        for (i, (actual_row, expected_row)) in actual.iter().zip(expected).enumerate() {
            for (j, (a, e)) in actual_row.iter().zip(expected_row).enumerate() {
                assert!(
                    is_zero(&(a - e)).unwrap(),
                    "entry ({i}, {j}): expected {e}, got {a}"
                );
            }
        }
    }
}
